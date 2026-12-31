"""Independent physical/reward verification of the unchanged K5S01 runtime."""
from scripts import analyze_five_skills as analysis
from myo import vertical_five_skills_reference_start

analysis.c = vertical_five_skills_reference_start

if __name__ == '__main__':
    analysis.main()
