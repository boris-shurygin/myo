"""Reuse the coded PPO runner with an explicit expanded-data contract."""
import argparse
from pathlib import Path
import sys

import torch

from . import train_vertical_motion
from .vertical_repertoire import (RepertoireEnv,repertoire,transfer,load_repertoire,evaluate_repertoire)


def main():
    torch.set_num_threads(1)
    if len(sys.argv)>1 and sys.argv[1]=='transfer':
        parser=argparse.ArgumentParser(description='Explicit same-weights dataset transfer')
        parser.add_argument('--parent',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args(sys.argv[2:]);transfer(args.parent,args.output)
    else:
        train_vertical_motion.main(env_type=RepertoireEnv,catalog=repertoire,
            load_checkpoint=load_repertoire,evaluator=evaluate_repertoire)


if __name__=='__main__':main()
