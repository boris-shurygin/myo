"""Reuse the physical verification/plots with the explicitly selected relative runtime."""
from scripts import analyze_five_skills as analysis
from myo import vertical_five_skills_relative

analysis.c=vertical_five_skills_relative

if __name__=='__main__':
    analysis.main()
