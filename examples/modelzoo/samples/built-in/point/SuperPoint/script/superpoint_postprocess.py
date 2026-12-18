# Copyright (c) ModelZoo. 2026-2026. All rights reserved.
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
import argparse
import ast
import logging
import os
from pathlib import Path
import sys
import time

sys.path.append('./pytorch-superpoint')

import matplotlib
matplotlib.use('Agg')  # solve error of tk
import cv2
from evaluations.descriptor_evaluation import compute_homography
from evaluations.detector_evaluation import compute_repeatability
from evaluations.detector_evaluation import warp_keypoints
from models.model_wrap import PointTracker
import numpy as np
from numpy.linalg import inv
from numpy.linalg import norm
from sklearn.metrics import average_precision_score
## torch
import torch
from torch.autograd import Variable
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim
import torch.utils.data
from tqdm import tqdm
import yaml

#from utils.losses import extract_patches
#from Train_model_heatmap import Train_model_heatmap
from utils.loader import dataLoader_test as dataLoader
from utils.loader import get_module
from utils.loader import get_save_path
from utils.print_tool import datasize
from utils.utils import filter_points
from utils.utils import warp_points
from utils.var_dim import squeezeToNumpy
from utils.var_dim import toNumpy


def export_descriptor(config, output_dir, args):

    # basic settings
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logging.info("train on device: %s", device)
    with open(os.path.join(output_dir, "config.yml"), "w") as f:
        yaml.dump(config, f, default_flow_style=False)   # 将config 对象以yml 格式存入文件f中，存在output路径中
    save_path = get_save_path(output_dir)  # save_path = output_dir / 'checkpoints'
    save_output = save_path / "../predictions"  # save_output = './npz_result/predictions/'
    os.makedirs(save_output, exist_ok=True)  # 递归地创建多级目录（文件夹），如果目录已经存在则不会报错(exist_ok)。

    output_matches = True
    subpixel = config["model"]["subpixel"]["enable"]            # true
    patch_size = config["model"]["subpixel"]["patch_size"]      # 5

    task = config["data"]["dataset"]                            # hpatches
    data = dataLoader(config, dataset=task)  # 读数据图片
    test_set, test_loader = data["test_set"], data["test_loader"]
    datasize(test_loader, config, tag="test")

    ## load pretrained
    val_model_heatmap = get_module("", config["front_end_model"])  # Val_model_heatmap
    val_agent = val_model_heatmap(config["model"], device=device)
    val_agent.loadModel()

    ## tracker
    tracker = PointTracker(max_length=2, nn_thresh=val_agent.nn_thresh)

    ###### check!!!
    count = 0
    for sample in tqdm(test_loader):

        img_0, img_1 = sample["image"], sample["warped_image"]
        img_0 = img_0[0]
        img_1 = img_1[0]

        # first image, no matches
        # img = img_0
        def get_pts_desc_from_agent(val_agent, img):
            """
            pts: list [numpy (3, N)]
            desc: list [numpy (256, N)]
            """
            heatmap_batch = val_agent.run(args.result_path,
                img
            )
            pts = val_agent.heatmap_to_pts()
            if subpixel:
                pts = val_agent.soft_argmax_points(pts, patch_size=patch_size)
            # heatmap, pts to desc
            desc_sparse = val_agent.desc_to_sparseDesc()
            outs = {"pts": pts[0], "desc": desc_sparse[0]}
            return outs

        def transpose_np_dict(outs):
            for entry in list(outs):
                outs[entry] = outs[entry].transpose()

        outs = get_pts_desc_from_agent(val_agent, img_0)  # 处理img_0
        pts, desc = outs["pts"], outs["desc"]  # pts: np [3, N] , (x,y, conf);   desc: [512, N] 描述子特征向量

        if output_matches == True:
            tracker.update(pts, desc)
        # save keypoints
        pred = {"image": squeezeToNumpy(sample["imagetensor"])}
        pred.update({"prob": pts.transpose(), "desc": desc.transpose()})  # 转置， [3, N] -> [N,3]
        # second image, output matches
        outs = get_pts_desc_from_agent(val_agent, img_1)  # 处理img_1
        pts, desc = outs["pts"], outs["desc"]
        if output_matches == True:
            tracker.update(pts, desc)

        pred.update({"warped_image": squeezeToNumpy(sample["warped_imagetensor"])})
        pred.update(
            {
                "warped_prob": pts.transpose(),
                "warped_desc": desc.transpose(),
                "homography": squeezeToNumpy(sample["homography"]),
            }
        )

        if output_matches == True:
            matches = tracker.get_matches()
            pred.update({"matches": matches.transpose()})

        # clean last descriptor
        tracker.clear_desc()
        filename = str(count)
        path = Path(save_output, "{}.npz".format(filename))
        np.savez_compressed(path, **pred)
        count += 1


def isfloat(value):
    try:
        float(value)
        return True
    except ValueError:
        return False


def find_files_with_ext(directory, extension='.npz', if_int=True):
    list_of_files = []
    if extension == ".npz":
        for file_name in os.listdir(directory):
            if file_name.endswith(extension):
                list_of_files.append(file_name)
    if if_int:
        list_of_files = [e for e in list_of_files if isfloat(e[:-4])]  # 没有做任何处理
    return list_of_files


def to3dim(img):
    if img.ndim == 2:
        img = img[:, :, np.newaxis]
    return img


def evaluate(args, **options):
    path = './npz_result/predictions/'
    files = find_files_with_ext(path)  # 返回所有npz后缀的文件名
    correctness = []                   #
    est_h_mean_dist = []
    repeatability = []
    mscore = []
    m_ap = []
    localization_err = []
    rep_thd = 3
    save_file = os.path.join(path, "result.txt")
    inliers_method = 'cv'
    compute_map = True
    verbose = True
    top_k = 1000

    reproduce = True
    if reproduce:
        logging.info("reproduce = True")
        np.random.seed(0)

    files.sort(key=lambda x: int(x[:-4]))  # 文件名 转成数字并按照数字排序

    for f in tqdm(files):
        f_num = f[:-4]
        data = np.load(path + '/' + f)

        real_h = data['homography']
        image = data['image']
        warped_image = data['warped_image']
        keypoints = data['prob'][:, [1, 0]]
        warped_keypoints = data['warped_prob'][:, [1, 0]]

        if args.homography:
            # estimate result
            ##### check
            homography_thresh = [1, 3, 5, 10, 20, 50]
            #####
            result = compute_homography(data, correctness_thresh=homography_thresh)
            correctness.append(result['correctness'])

            # est_h_mean_dist.append(result['mean_dist'])
            # compute matching score
            def warp_labels(pnts, homography, h, w):
                pnts = torch.tensor(pnts).long()
                homography = torch.tensor(homography, dtype=torch.float32)
                warped_pnts = warp_points(torch.stack((pnts[:, 0], pnts[:, 1]), dim=1),
                                          homography)  # check the (x, y)
                warped_pnts = filter_points(warped_pnts, torch.tensor([w, h])).round().long()
                return warped_pnts.numpy()

            #from numpy.linalg import inv
            h, w = image.shape
            unwarped_pnts = warp_labels(warped_keypoints, inv(real_h), h, w)
            score = (result['inliers'].sum() * 2) / (keypoints.shape[0] + unwarped_pnts.shape[0])
            mscore.append(score)
            # compute map
            if compute_map:
                def get_matches(data, keypoints, warped_keypoints):

                    desc = data['desc']
                    warped_desc = data['warped_desc']

                    nn_thresh = 1.2
                    #print("nn threshold: ", nn_thresh)
                    tracker = PointTracker(max_length=2, nn_thresh=nn_thresh)
                    # matches = tracker.nn_match_two_way(desc, warped_desc, nn_)
                    tracker.update(keypoints.T, desc.T)
                    tracker.update(warped_keypoints.T, warped_desc.T)
                    matches = tracker.get_matches().T
                    mscores = tracker.get_mscores().T


                    return matches, mscores

                def get_inliers(matches, h, epi=3, verbose=False):
                    """
                    input:
                        matches: numpy (n, 4(x1, y1, x2, y2))
                        h (ground truth homography): numpy (3, 3)
                    """
                    # warp points
                    warped_points = warp_keypoints(matches[:, :2], h)  # make sure the input fits the (x,y)

                    # compute point distance
                    dist = np.linalg.norm(warped_points - matches[:, 2:4],
                                          ord=None, axis=1)
                    inliers = dist < epi
                    if verbose:
                        logging.info("Total matches: %s, inliers: %s, percentage: %s",
                                     inliers.shape[0], inliers.sum(),
                                     inliers.sum() / inliers.shape[0])

                    return inliers

                def get_inliers_cv(matches, h=None, epi=3, verbose=False):
                    # count inliers: use opencv homography estimation
                    # Estimate the homography between the matches using RANSAC
                    h, inliers = cv2.findHomography(matches[:, [0, 1]],
                                                    matches[:, [2, 3]],
                                                    cv2.RANSAC)
                    inliers = inliers.flatten()
                    return inliers

                def compute_ap(m_test, m_score):

                    average_precision = average_precision_score(m_test, m_score)

                    return average_precision

                def flip_arr(arr):
                    return arr.max() - arr

                if args.sift:
                    if result is None:
                        raise ValueError("result is None")
                    matches, mscores = result['matches'], result['mscores']
                else:
                    matches, mscores = get_matches(data, keypoints, warped_keypoints)

                real_h = data['homography']
                if inliers_method == 'gt':
                    # use ground truth homography
                    inliers = get_inliers(matches, real_h, epi=3, verbose=verbose)
                else:
                    # use opencv estimation as inliers
                    inliers = get_inliers_cv(matches, real_h, epi=3, verbose=verbose)

                ## distance to confidence
                if args.sift:
                    m_flip = flip_arr(mscores[:])  # for sift
                else:
                    m_flip = flip_arr(mscores[:, 2])

                if inliers.shape[0] > 0 and inliers.sum() > 0:
#                     m_flip = flipArr(m_flip)
                    # compute ap
                    ap = compute_ap(inliers, m_flip)
                else:
                    ap = 0

                m_ap.append(ap)


    if args.homography:
        correctness_ave = np.array(correctness).mean(axis=0)
        # est_h_mean_dist = np.array(est_h_mean_dist)
        mscore_m = np.array(mscore).mean(axis=0)
        if compute_map:
            map_m = np.array(m_ap).mean()
            logging.info("mean AP %s", map_m)

        logging.info("end")



if __name__ == '__main__':
    import argparse


    logging.basicConfig(format='[%(asctime)s %(levelname)s] %(message)s',
                        datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_path", type=str, required=False, help="img path",
                        default="./pytorch-superpoint/configs/magicpoint_repeatability_heatmap.yaml")
    parser.add_argument("--result_path", type=str, required=False, default="./out/result/bin", help="result path")
    #parser.add_argument("--npz_path", type=str, default="./", help="npz_path")
    parser.add_argument("--sift", type=ast.literal_eval, default=False, help="sift, default is false.")
    parser.add_argument("--outputImg", type=ast.literal_eval, default=True,
                        help="outputImg, default is true.")
    parser.add_argument("--repeatibility", type=ast.literal_eval, default=True,
                        help="repeatibility, default is true.")
    parser.add_argument("--homography", type=ast.literal_eval, default=True,
                        help="homography, default is true.")
    parser.add_argument("--plotMatching", type=ast.literal_eval, default=True,
                        help="plotMatching, default is true.")
    args = parser.parse_args()
    args = parser.parse_args()
    with open(args.img_path, "r") as f:
        config = yaml.safe_load(f)  # 加载yml 文件，保存在config 对象中
    output_dir = "./npz_result"
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    export_descriptor(config, output_dir, args)
    evaluate(args)
