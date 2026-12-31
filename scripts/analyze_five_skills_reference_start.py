"""Verify rest-only acceptance with the reference-start checkpoint loader."""
from scripts import analyze_five_skills as analysis
from myo import vertical_five_skills_reference_start

analysis.c=vertical_five_skills_reference_start

if __name__=='__main__':
    analysis.main()
