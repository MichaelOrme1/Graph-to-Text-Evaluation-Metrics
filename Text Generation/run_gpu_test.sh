#!/bin/bash
#SBATCH --job-name=gpu_test
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --output=output_%j.txt

source activate /home/v_suarez_paniagua/.conda/envs/LoCS
python src/utils/gpu_test.py
