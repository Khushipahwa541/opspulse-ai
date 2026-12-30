import argparse
from .data import generate, featurize

def main():
    p=argparse.ArgumentParser(description="Generate reproducible synthetic service telemetry.")
    p.add_argument("--output",default="telemetry.csv")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--days",type=int,default=24)
    a=p.parse_args()
    featurize(generate(a.seed,a.days)).to_csv(a.output,index=False)
    print(a.output)

if __name__=="__main__":main()
