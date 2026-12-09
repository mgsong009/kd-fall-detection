"""Check the live C loopback monitor response, without touching any training data."""

import argparse
import json
from urllib.request import urlopen

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    with urlopen(base, timeout=10) as response:
        html = response.read().decode("utf-8")
        assert response.status == 200 and "실험 C" in html
    with urlopen(base + "/progress.json", timeout=10) as response:
        state = json.loads(response.read())
        assert response.status == 200
    assert all(
        k in state
        for k in [
            "run_id",
            "completed_students",
            "planned_students",
            "completed_folds",
            "max_folds",
            "updated_at",
            "jobs",
            "process_alive",
            "seconds_since_update",
            "smoke_only",
        ]
    )
    assert len(state["jobs"]) == state["planned_jobs"]
    print(
        json.dumps(
            {
                "status": "passed",
                "run_id": state["run_id"],
                "smoke_only": state["smoke_only"],
                "process_alive": state["process_alive"],
                "planned_jobs": state["planned_jobs"],
            }
        )
    )
