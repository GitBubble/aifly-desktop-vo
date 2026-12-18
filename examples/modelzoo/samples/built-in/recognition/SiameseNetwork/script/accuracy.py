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

import os
import re
import argparse
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

DISSIMILARITY_THRESHOLD = 0.9


def parse_txt(file_txt):
    parts = re.split(r'\[Separate line\]|\[Result line\]', file_txt.strip())
    
    parts = [part.strip() for part in parts if part.strip()]
    
    result_info = {}
    result_part = parts[-1] if parts else ''
    result_match = re.search(r'Dissimilarity: (\d+\.\d+) , label: (\d+)', result_part)
    if result_match:
        result_info['dissimilarity'] = float(result_match.group(1))
        result_info['label'] = int(result_match.group(2))
    
    is_same = result_info["dissimilarity"] <= DISSIMILARITY_THRESHOLD
    is_diff = result_info["dissimilarity"] > DISSIMILARITY_THRESHOLD
    label_same = result_info["label"] == 0
    label_diff = result_info["label"] == 1
    return (is_diff and label_diff) or (is_same and label_same)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SiameseNetwork accuracy evaluation")
    parser.add_argument("--output_dir", default="out/result/txt", help="Directory containing result txt files")
    parser.add_argument("--result_file", default="out/result/result.txt", help="Output result file path")
    parser.add_argument("--ground_truth", default=None,
                        help="Ground truth file (optional, label is embedded in result txt)")
    args = parser.parse_args()

    txt_dir = args.output_dir
    file_num = 0
    correct_num = 0
    for root, dirs, files in os.walk(txt_dir):
        file_num = len(files)
        for file in files:
            with open(os.path.join(root, file), "r") as f:
                res = parse_txt(f.read())
                correct_num += 1 if res else 0
    print_result = f"acc: {(correct_num / file_num) * 100:.3f}%"
    os.makedirs(os.path.dirname(args.result_file), exist_ok=True)
    with open(args.result_file, "w") as f:
        f.write(print_result)
    logger.info(print_result)
