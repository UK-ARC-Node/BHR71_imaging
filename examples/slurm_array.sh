#!/bin/bash
# Run one step of aca_line_imaging as a SLURM job array: one array task per pending job.
#
#   python -m aca_line_imaging clean --config bhr71.yaml --list > clean_jobs.txt
#   sbatch --array=1-$(wc -l < clean_jobs.txt) examples/slurm_array.sh clean_jobs.txt
#
# Each line of the job file is a complete command (as printed by --list, optionally with --casa/--mpi),
# so the array task simply runs its line.  Jobs that finished meanwhile skip themselves.
#SBATCH --job-name=aca_line_imaging
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
command=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
echo "$(date) $command"
eval "$command"
