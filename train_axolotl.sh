#!/bin/bash
#SBATCH --job-name=train-axolotl-gemma
#SBATCH --output=log/axolotl_%j.out
#SBATCH --error=log/axolotl_%j.out
#SBATCH --partition=tp1-an1
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=28
#SBATCH --mem=2000G
#SBATCH --nodelist=cnode2-003,cnode2-004

export CONT="/mnt/shared/tp1-an1/alex/axolotl_gemma3.sqsh"
export WORKDIR="/mnt/home/ntuspeechlabtaipei1/GemmaOmni"
export GPUS_PER_NODE=8
export NNODES=$SLURM_NNODES
export WORLD_SIZE=$((NNODES * GPUS_PER_NODE))
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n1)
export MASTER_PORT=$((10000 + SLURM_JOB_ID % 50000))

export OMP_NUM_THREADS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

SRUN_ARGS="--wait=60 --kill-on-bad-exit=1 \
  --container-image=$CONT \
  --container-mount-home \
  --container-mounts=$WORKDIR:$WORKDIR,/mnt/home/ntuspeechlabtaipei1/:/mnt/home/ntuspeechlabtaipei1/,/mnt/home/ntuspeechlabtaipei1/GemmaOmni:/mnt/home/ntuspeechlabtaipei1/GemmaOmni,/mnt/home/ntuspeechlabtaipei1/.cache:/root/.cache \
  --container-workdir=$WORKDIR \
  --container-writable \
  --gpus-per-task=$GPUS_PER_NODE"

cd $WORKDIR

srun $SRUN_ARGS bash -c \
"source ~/miniconda3/bin/activate axolotl;torchrun \
  --nnodes $NNODES \
  --nproc_per_node $GPUS_PER_NODE \
  --rdzv_backend c10d \
  --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
  -m axolotl.cli.train \
  --config ./test.yaml"

echo "END TIME: $(date)"

