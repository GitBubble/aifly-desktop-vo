# Copyright (c) ModelZoo. 2025-2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
IoU-based detection evaluation toolkit for PaddleOCR text detection.
Provides polygon-level precision, recall and F1-score computation
with support for one-to-one, one-to-many, and many-to-one matching
strategies between ground truth and predicted text regions.
"""

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

logger = logging.getLogger(__name__)

_MATCH_OO = "OO"
_MATCH_OM = "OM"
_MATCH_MO = "MO"
_SKIP_TAG = "don't care"
_RND = 4
_MAT_LIMIT = 100


def _safe_polygon(coords):
    """Build a validated polygon, returning None if geometry is degenerate."""
    poly = Polygon(coords)
    if not poly.is_valid or not poly.is_simple:
        return None
    return poly


def _poly_area(coords):
    """Compute the area of a polygon from raw coordinate list."""
    return Polygon(coords).area


def _overlap_area(coords_a, coords_b):
    """Compute the intersection area between two polygons."""
    return Polygon(coords_a).intersection(Polygon(coords_b)).area


def _centroid_distance(pts_a, pts_b):
    """Euclidean distance between centroids of two point sets."""
    diff = np.mean(pts_a, axis=0) - np.mean(pts_b, axis=0)
    return float((diff ** 2).sum() ** 0.5)


def _bounding_diag(pts):
    """Diagonal length of the bounding box enclosing a point set."""
    arr = np.asarray(pts)
    dx = arr[:, 0].max() - arr[:, 0].min()
    dy = arr[:, 1].max() - arr[:, 1].min()
    return float((dx ** 2 + dy ** 2) ** 0.5)


def _hmean(p, r):
    """Harmonic mean of precision and recall."""
    s = p + r
    return 0.0 if s == 0 else 2.0 * p * r / s


class _EvalContext:
    """Mutable container holding per-image evaluation state."""

    def __init__(self):
        self.gt_boxes = []
        self.pred_boxes = []
        self.gt_pts = []
        self.pred_pts = []
        self.gt_skip_idx = []
        self.pred_skip_idx = []
        self.pairs = []
        self.log = ""
        self.r_mat = np.empty([1, 1])
        self.p_mat = np.empty([1, 1])
        self.gt_matched = None
        self.pred_matched = None
        self.r_accum = 0.0
        self.p_accum = 0.0
        self.r_val = 0
        self.p_val = 0
        self.h_val = 0


class DetectionDetEvalEvaluator(object):
    """Multi-strategy polygon matching evaluator for text detection."""

    def __init__(
        self,
        area_recall_constraint=0.7, area_precision_constraint=0.3,
        ev_param_ind_center_diff_thr=1,
        mtype_oo_o=1.0, mtype_om_o=0.7, mtype_om_m=1.0
    ):
        logger.debug("Init evaluator: r=%.2f p=%.2f", area_recall_constraint, area_precision_constraint)
        self._r_thr = area_recall_constraint
        self._p_thr = area_precision_constraint
        self._dist_thr = ev_param_ind_center_diff_thr
        self._w_oo = mtype_oo_o
        self._w_om = mtype_om_o
        self._w_mo = mtype_om_m

    def _collect_gt(self, gt, ctx):
        """Populate ground-truth boxes and skip-list from annotation list."""
        for entry in gt:
            pts = entry['points']
            if _safe_polygon(pts) is None:
                logger.warning("Skip invalid GT polygon")
                continue
            ctx.gt_boxes.append(pts)
            ctx.gt_pts.append(pts)
            if entry.get('ignore', False):
                ctx.gt_skip_idx.append(len(ctx.gt_boxes) - 1)

    def _collect_pred(self, pred, ctx):
        """Populate predicted boxes, marking those overlapping skip-zones."""
        for entry in pred:
            pts = entry['points']
            if _safe_polygon(pts) is None:
                logger.warning("Skip invalid pred polygon")
                continue
            ctx.pred_boxes.append(pts)
            ctx.pred_pts.append(pts)
            cur_idx = len(ctx.pred_boxes) - 1
            if ctx.gt_skip_idx:
                self._mark_pred_in_skip_zone(pts, cur_idx, ctx)

    def _mark_pred_in_skip_zone(self, pred_pts, pred_idx, ctx):
        """If a prediction overlaps a don't-care GT, tag it as skip."""
        for skip_i in ctx.gt_skip_idx:
            skip_box = ctx.gt_boxes[skip_i]
            inter = _overlap_area(skip_box, pred_pts)
            area = _poly_area(pred_pts)
            ratio = 0.0 if area == 0 else inter / area
            if ratio > self._p_thr:
                ctx.pred_skip_idx.append(pred_idx)
                break

    def _build_matrices(self, ctx):
        """Construct the recall and precision matrices for all GT/pred pairs."""
        n_gt = len(ctx.gt_boxes)
        n_pred = len(ctx.pred_boxes)
        shape = [n_gt, n_pred]
        ctx.r_mat = np.empty(shape)
        ctx.p_mat = np.empty(shape)
        ctx.gt_matched = np.zeros(n_gt, np.int8)
        ctx.pred_matched = np.zeros(n_pred, np.int8)
        for gi, gbox in enumerate(ctx.gt_boxes):
            for di, dbox in enumerate(ctx.pred_boxes):
                inter = _overlap_area(gbox, dbox)
                g_area = _poly_area(gbox)
                d_area = _poly_area(dbox)
                ctx.r_mat[gi, di] = 0.0 if g_area == 0 else inter / g_area
                ctx.p_mat[gi, di] = 0.0 if d_area == 0 else inter / d_area

    def _count_overlaps_for_gt(self, gi, ctx):
        """How many non-skip predictions have nonzero recall with GT[gi]."""
        cnt = 0
        for di in range(len(ctx.pred_boxes)):
            if di not in ctx.pred_skip_idx and ctx.r_mat[gi, di] > 0:
                cnt += 1
        return cnt

    def _count_overlaps_for_pred(self, di, ctx):
        """How many non-skip GTs have nonzero recall with pred[di]."""
        cnt = 0
        for gi in range(len(ctx.gt_boxes)):
            if gi not in ctx.gt_skip_idx and ctx.r_mat[gi, di] > 0:
                cnt += 1
        return cnt

    def _test_exclusive(self, gi, di, ctx):
        """True if both GT[gi] and pred[di] overlap exactly one counterpart."""
        return self._count_overlaps_for_gt(gi, ctx) == 1 and \
            self._count_overlaps_for_pred(di, ctx) == 1

    def _test_oto_match(self, gi, di, ctx):
        """Check if GT[gi] and pred[di] form a unique one-to-one match."""
        def r_ok(r, c):
            return ctx.r_mat[r, c] >= self._r_thr and ctx.p_mat[r, c] >= self._p_thr
        row_hits = sum(1 for j in range(len(ctx.pred_boxes)) if r_ok(gi, j))
        if row_hits != 1:
            return False
        col_hits = sum(1 for i in range(len(ctx.gt_boxes)) if r_ok(i, di))
        if col_hits != 1:
            return False
        return r_ok(gi, di)

    def _search_otm_match(self, gi, ctx):
        """Find predictions that together cover GT[gi] (one-to-many)."""
        total = 0.0
        indices = []
        for di in range(len(ctx.pred_boxes)):
            if ctx.gt_matched[gi] == 0 and ctx.pred_matched[di] == 0 \
                    and di not in ctx.pred_skip_idx:
                if ctx.p_mat[gi, di] >= self._p_thr:
                    total += ctx.r_mat[gi, di]
                    indices.append(di)
        if round(total, _RND) >= self._r_thr:
            return True, indices
        return False, []

    def _search_mto_match(self, di, ctx):
        """Find GTs that together cover pred[di] (many-to-one)."""
        total = 0.0
        indices = []
        for gi in range(len(ctx.gt_boxes)):
            if ctx.gt_matched[gi] == 0 and ctx.pred_matched[di] == 0 \
                    and gi not in ctx.gt_skip_idx:
                if ctx.r_mat[gi, di] >= self._r_thr:
                    total += ctx.p_mat[gi, di]
                    indices.append(gi)
        if round(total, _RND) >= self._p_thr:
            return True, indices
        return False, []

    def _phase_oto(self, ctx):
        """Execute the one-to-one matching pass."""
        logger.debug("Phase: one-to-one")
        ctx.log += "Find one-to-one matches\n"
        for gi, _ in enumerate(ctx.gt_boxes):
            for di, _ in enumerate(ctx.pred_boxes):
                if ctx.gt_matched[gi] != 0 or ctx.pred_matched[di] != 0:
                    continue
                if gi in ctx.gt_skip_idx or di in ctx.pred_skip_idx:
                    continue
                if not self._test_oto_match(gi, di, ctx):
                    continue
                if not self._test_exclusive(gi, di, ctx):
                    ctx.log += "Match Discarded GT #%d with Det #%d not single overlap\n" % (gi, di)
                    continue
                gbox = ctx.gt_boxes[gi]
                dbox = ctx.pred_boxes[di]
                nd = _centroid_distance(gbox, dbox)
                nd /= _bounding_diag(gbox) + _bounding_diag(dbox)
                nd *= 2.0
                if nd >= self._dist_thr:
                    ctx.log += "Match Discarded GT #%d with Det #%d normDist: %s \n" % (gi, di, nd)
                    continue
                ctx.gt_matched[gi] = 1
                ctx.pred_matched[di] = 1
                ctx.r_accum += self._w_oo
                ctx.p_accum += self._w_oo
                ctx.pairs.append({'gt': gi, 'det': di, 'type': _MATCH_OO})
                ctx.log += "Match GT #%d with Det #%d\n" % (gi, di)

    def _phase_otm(self, ctx):
        """Execute the one-to-many matching pass."""
        logger.debug("Phase: one-to-many")
        ctx.log += "Find one-to-many matches\n"
        for gi in range(len(ctx.gt_boxes)):
            if gi in ctx.gt_skip_idx:
                continue
            ok, dets = self._search_otm_match(gi, ctx)
            if not ok:
                continue
            ov = self._count_overlaps_for_gt(gi, ctx)
            ctx.log += "num_overlaps_gt=" + str(ov)
            if ov < 2:
                ctx.log += "Match Discarded GT #%d with Det #%s not single overlap\n" % (gi, dets)
                continue
            ctx.gt_matched[gi] = 1
            w = self._w_oo if len(dets) == 1 else self._w_om
            ctx.r_accum += w
            ctx.p_accum += self._w_oo if len(dets) == 1 else self._w_om * len(dets)
            tag = _MATCH_OO if len(dets) == 1 else _MATCH_OM
            ctx.pairs.append({'gt': gi, 'det': dets, 'type': tag})
            for di in dets:
                ctx.pred_matched[di] = 1
            ctx.log += "Match GT #%d with Det #%s\n" % (gi, dets)

    def _phase_mto(self, ctx):
        """Execute the many-to-one matching pass."""
        logger.debug("Phase: many-to-one")
        ctx.log += "Find many-to-one matches\n"
        for di in range(len(ctx.pred_boxes)):
            if di in ctx.pred_skip_idx:
                continue
            ok, gts = self._search_mto_match(di, ctx)
            if not ok:
                continue
            if self._count_overlaps_for_pred(di, ctx) < 2:
                ctx.log += "Match Discarded GT #%s with Det #%d not single overlap\n" % (gts, di)
                continue
            ctx.pred_matched[di] = 1
            w = self._w_oo if len(gts) == 1 else self._w_mo
            ctx.r_accum += w if len(gts) == 1 else self._w_mo * len(gts)
            ctx.p_accum += self._w_oo if len(gts) == 1 else self._w_mo
            tag = _MATCH_OO if len(gts) == 1 else _MATCH_MO
            ctx.pairs.append({'gt': gts, 'det': di, 'type': tag})
            for gi in gts:
                ctx.gt_matched[gi] = 1
            ctx.log += "Match GT #%s with Det #%d\n" % (gts, di)

    def _finalize_metrics(self, ctx):
        """Compute final recall, precision, hmean for the image."""
        n_gt_care = len(ctx.gt_boxes) - len(ctx.gt_skip_idx)
        n_pred_care = len(ctx.pred_boxes) - len(ctx.pred_skip_idx)
        if n_gt_care == 0:
            ctx.r_val = float(1)
            ctx.p_val = float(0) if len(ctx.pred_boxes) > 0 else float(1)
        elif n_pred_care == 0:
            ctx.r_val = float(ctx.r_accum) / n_gt_care
            ctx.p_val = 0.0
        else:
            ctx.r_val = float(ctx.r_accum) / n_gt_care
            ctx.p_val = float(ctx.p_accum) / n_pred_care
        ctx.h_val = _hmean(ctx.p_val, ctx.r_val)
        return n_gt_care, n_pred_care

    def evaluate_image(self, gt, pred):
        """Evaluate a single image: returns dict of metrics and match details."""
        logger.info("evaluate_image: gt=%d pred=%d", len(gt), len(pred))
        ctx = _EvalContext()

        self._collect_gt(gt, ctx)
        ctx.log += "GT rectangles: %d" % len(ctx.gt_boxes)
        if ctx.gt_skip_idx:
            ctx.log += " (%d %s)\n" % (len(ctx.gt_skip_idx), _SKIP_TAG)
        else:
            ctx.log += "\n"

        self._collect_pred(pred, ctx)
        ctx.log += "DET rectangles: %d" % len(ctx.pred_boxes)
        if ctx.pred_skip_idx:
            ctx.log += " (%d %s)\n" % (len(ctx.pred_skip_idx), _SKIP_TAG)
        else:
            ctx.log += "\n"

        if len(ctx.gt_boxes) == 0:
            ctx.r_val = 1
            ctx.p_val = 0 if len(ctx.pred_boxes) > 0 else 1

        if len(ctx.pred_boxes) > 0:
            self._build_matrices(ctx)
            self._phase_oto(ctx)
            self._phase_otm(ctx)
            self._phase_mto(ctx)
            n_gt_care, n_pred_care = self._finalize_metrics(ctx)
        else:
            n_gt_care = len(ctx.gt_boxes) - len(ctx.gt_skip_idx)
            n_pred_care = 0

        logger.info("Image result: r=%.4f p=%.4f h=%.4f", ctx.r_val, ctx.p_val, ctx.h_val)

        return {
            'precision': ctx.p_val,
            'recall': ctx.r_val,
            'hmean': ctx.h_val,
            'pairs': ctx.pairs,
            'recallMat': [] if len(ctx.pred_boxes) > _MAT_LIMIT else ctx.r_mat.tolist(),
            'precisionMat': [] if len(ctx.pred_boxes) > _MAT_LIMIT else ctx.p_mat.tolist(),
            'gtPolPoints': ctx.gt_pts,
            'detPolPoints': ctx.pred_pts,
            'gtCare': n_gt_care,
            'detCare': n_pred_care,
            'gtDontCare': ctx.gt_skip_idx,
            'detDontCare': ctx.pred_skip_idx,
            'recallAccum': ctx.r_accum,
            'precisionAccum': ctx.p_accum,
            'evaluationLog': ctx.log
        }

    def combine_results(self, results):
        """Aggregate per-image results into overall method-level metrics."""
        logger.debug("Aggregating %d results", len(results))
        total_gt = 0
        total_pred = 0
        sum_r = 0.0
        sum_p = 0.0
        for res in results:
            total_gt += res['gtCare']
            total_pred += res['detCare']
            sum_r += res['recallAccum']
            sum_p += res['precisionAccum']
        final_r = 0.0 if total_gt == 0 else sum_r / total_gt
        final_p = 0.0 if total_pred == 0 else sum_p / total_pred
        final_h = _hmean(final_p, final_r)
        logger.info("Aggregate: r=%.4f p=%.4f h=%.4f", final_r, final_p, final_h)
        return {'precision': final_p, 'recall': final_r, 'hmean': final_h}


def _parse_annotation_list(raw_list):
    """Extract points and text from a raw annotation list."""
    parsed = []
    for ann in raw_list:
        parsed.append({
            "points": ann.get("points", []),
            "text": ann.get("text", ""),
        })
    return parsed


def _load_prediction_json(path, out_list, base_img_dir="../datasets/xfund_ppocr/images/"):
    """Read a prediction JSON and append converted entries to out_list."""
    try:
        with open(path, 'r', encoding='utf-8') as fp:
            raw = json.load(fp)
        for rec in raw:
            name = rec.get("img_name", "")
            entry = {"img": os.path.join(base_img_dir, name), "pre": []}
            if rec.get("pre"):
                entry["pre"] = _parse_annotation_list(rec["pre"])
            out_list.append(entry)
        logger.info("Converted: %s", os.path.basename(path))
        return True
    except Exception as exc:
        logger.error("Failed %s: %s", path, exc)
        return False


def _scan_prediction_dir(folder, out_list, base_img_dir="../datasets/xfund_ppocr/images/"):
    """Scan a directory for prediction JSON files and convert all."""
    files = list(Path(folder).glob("*.json"))
    if not files:
        logger.warning("No JSON files in %s", folder)
        return
    logger.info("Found %d JSON files", len(files))
    ok = 0
    fail = 0
    for fp in files:
        if _load_prediction_json(str(fp), out_list, base_img_dir):
            ok += 1
        else:
            fail += 1
    logger.info("Done: ok=%d fail=%d", ok, fail)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description='PaddleOCR det IoU evaluation')
    parser.add_argument('--gt_path', type=str, default="./end_gt_xfund.json")
    parser.add_argument('--out_path', type=str, default="./out/result/txt/")
    args = parser.parse_args()

    evaluator = DetectionDetEvalEvaluator()

    with open(args.gt_path, "r") as fp:
        gt_data = json.load(fp)

    predictions = []
    _scan_prediction_dir(args.out_path, predictions)

    all_results = []
    for pred_entry in predictions:
        img_path = pred_entry["img"]
        logger.info("Processing: %s", img_path)
        stem = Path(img_path).stem
        matched_gt = []
        for gt_entry in gt_data:
            if stem in gt_entry.get("img", ""):
                matched_gt = gt_entry["gt"]
                break
        pred_list = pred_entry["pre"]
        for g, p in zip([matched_gt], [pred_list]):
            all_results.append(evaluator.evaluate_image(g, p))

    overall = evaluator.combine_results(all_results)
    logger.info("Final: %s", overall)
