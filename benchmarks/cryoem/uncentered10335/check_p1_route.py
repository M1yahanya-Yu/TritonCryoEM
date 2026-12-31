"""Determine authoritative post-Phase-1 route from phase1_600.pt + verify record."""
import json
import pathlib
import sys
import torch


def main() -> int:
    w = pathlib.Path(sys.argv[1]).expanduser().resolve()
    st = torch.load(w / "phase1" / "phase1_600.pt", map_location="cpu", weights_only=True)
    sym = st.get("symmetry")
    sw = int(st.get("switched_after", 0))
    if sym == "D2" and sw in (420, 480):
        vf = w / "phase1" / f"verify{sw}.json"
        rec = json.loads(vf.read_text(encoding="utf-8-sig"))
        if rec.get("passed") is True and rec.get("selected_group") == "D2" and rec.get("t") == sw:
            print("BRANCH_A_D2")
            return 0
        raise SystemExit(f"Inconsistent D2 verify record: {rec}")
    if sym == "C1" and sw == 0:
        print("BRANCH_B_C1")
        return 0
    raise SystemExit(f"Unexpected Phase 1 final state: symmetry={sym}, switched_after={sw}")


if __name__ == "__main__":
    raise SystemExit(main())
