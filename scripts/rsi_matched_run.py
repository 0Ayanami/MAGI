"""Five actual runs per arm on a fixed, registered LIBERO cohort."""

from collections import Counter

from rsi_abc_run import ABCampaign
from rsi_iter_run import STOCK, frozen_write, main, read_json


class MatchedCampaign(ABCampaign):
    def admitted(self):
        cases = self.pool["cases"]
        cohorts = Counter(case["cohort"] for case in cases)
        if (self.pool.get("experiment") != "matched_abc" or self.pool["max_round"] != 5
                or cohorts != {"historical_failure": 8, "historical_success": 5}
                or self.freeze.get("c_evidence") != "event_crop_v1"):
            raise ValueError("Expected the registered matched five-round experiment")
        return cases

    def screen(self):
        raise ValueError("The matched experiment runs all registered tasks without a fresh admission screen")

    def retry_case(self, case, gpu):
        policies = {arm: STOCK for arm in "BC"}
        histories = {arm: [] for arm in "BC"}
        success = {arm: [] for arm in "ABC"}
        previous = {}
        shared_first = None
        for step in range(1, self.pool["max_round"] + 1):
            offset = (case["order"] + step - 2) % 3
            for arm in "ABC"[offset:] + "ABC"[:offset]:
                path = self.stock
                if arm in "BC" and step > 1:
                    predecessor = shared_first if step == 2 else previous[arm]
                    path, policies[arm], error = self.branch_policy(
                        case, arm, step, predecessor, policies[arm], histories[arm], allow_success=True)
                    if error:
                        raise RuntimeError(f"{case['case_id']} {arm} round {step}: {error}")
                _, metadata, outcome = self.run_trial(case, gpu, step, arm, path, require_controls=True)
                if outcome["initial_state_sha256"] != case["expected_initial_state_sha256"]:
                    raise ValueError(f"{case['case_id']} {arm} round {step} differs from the registered initial state")
                previous[arm] = metadata, outcome
                if step == 1 and arm == "A":
                    shared_first = previous[arm]
                success[arm].append(outcome["success"])
        receipt = self.batch / "case_results" / f"{case['case_id']}.json"
        receipt_gpu = read_json(receipt)["gpu"] if receipt.is_file() else gpu
        frozen_write(receipt, {
            "case_id": case["case_id"], "cohort": case["cohort"], "gpu": receipt_gpu, "success_by_round": success,
        })
        print(f"{case['case_id']}: five scored rounds per arm {success}", flush=True)


if __name__ == "__main__":
    main(MatchedCampaign, expected_retries=4, expected_cases=13, allow_worker_subset=True)
