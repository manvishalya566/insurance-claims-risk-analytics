"""Run the full pipeline: data -> analysis -> model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import generate_data, analysis, model

if __name__ == "__main__":
    generate_data.DATA_DIR.mkdir(exist_ok=True)
    pol, clm = generate_data.generate()
    pol.to_csv(generate_data.DATA_DIR / "policies.csv", index=False)
    clm.to_csv(generate_data.DATA_DIR / "claims.csv", index=False)
    print(f"Generated {len(pol):,} policies, {len(clm):,} claims\n")
    analysis.run()
    print("\n" + "=" * 50 + "\n")
    model.run()
