@echo off
call "%~dp0view-rlmuscle.cmd" --mujoco --quasistatic --bone-motion --contacts both --soft-bindings --inter-muscle-links --biceps-profile aniso-volume %*
