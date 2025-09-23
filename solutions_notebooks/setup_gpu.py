#!/usr/bin/env python3
import os
import subprocess

def get_free_gpu(min_free_mem=2000, max_util=10):
    """
    Pick the first GPU that looks idle enough:
      - at least `min_free_mem` MB free memory
      - less than `max_util` % utilization
    Returns the GPU index, or None if none found.
    """
    try:
        # Ask nvidia-smi for free memory and utilization
        result = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,utilization.gpu",
                "--format=csv,nounits,noheader"
            ],
            encoding="utf-8"
        )

        for idx, line in enumerate(result.strip().split("\n")):
            # Example line: "23990, 0"
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                print(f"Skipping malformed line: {line}")
                continue

            try:
                mem_free = int(parts[0])
                util = int(parts[1])
            except ValueError:
                print(f"Could not parse numbers from: {line}")
                continue

            print(f"GPU {idx}: free {mem_free} MB, util {util}%")

            if mem_free >= min_free_mem and util <= max_util:
                return idx

    except subprocess.CalledProcessError as e:
        print("Error running nvidia-smi:", e)

    return None


def assign_gpu(min_free_mem=2000, max_util=10):
    gpu_id = get_free_gpu(min_free_mem, max_util)
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print(f"✅ Assigned to GPU {gpu_id}")
        return gpu_id
    else:
        print("❌ No suitable GPU found!")
        return None


if __name__ == "__main__":
    assign_gpu()
    # Now import torch/tensorflow/etc. *after* this line
    # Example:
    # import torch
    # print(torch.cuda.device_count())

