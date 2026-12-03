"""Run a single shared A baseline followed by distinct, bounded B and C branches."""

from rsi_iter_run import Campaign, STOCK, frozen_write, main, outcome
from rsi_run import digest


class ABCampaign(Campaign):
    def screen_one(self, case, gpu):
        trial_id, path, result = self.run_trial(
            case, gpu, 1, "A", self.stock, phase="screen", require_controls=True,
        )
        return {**case, "gpu": gpu, "screen_trial": trial_id, "success": result["success"],
                "initial_state_sha256": result["initial_state_sha256"],
                "screen_eval_metadata": path.relative_to(self.batch).as_posix(),
                "screen_eval_sha256": digest(path)}

    def retry_case(self, selected, gpu):
        from rsi_abc_propose import propose_abc
        from rsi_iter_propose import updated_policy

        case = {key: value for key, value in selected.items() if key not in {
            "gpu", "screen_trial", "success", "screen_eval_metadata", "screen_eval_sha256",
        }}
        baseline = outcome(self.batch, selected["screen_trial"])
        previous = {arm: baseline for arm in "BC"}
        first_success = dict.fromkeys("BC")
        policies = {arm: STOCK for arm in "BC"}
        history = {arm: [] for arm in "BC"}
        failed_calls = {}
        for step in range(2, 2 + self.pool["max_retries"]):
            order = "BC" if (case["order"] + step) % 2 == 0 else "CB"
            for arm in order:
                if first_success[arm] is not None or arm in failed_calls:
                    continue
                if self.cancel.is_set():
                    raise RuntimeError("Experiment interrupted")
                previous_file, previous_result = previous[arm]
                if previous_result["success"] is not False:
                    raise ValueError("Branch evolution requires a scored failed predecessor")
                folder = self.batch / "proposals" / case["case_id"] / arm / f"r{step:02d}"
                run_info = {
                    "arm": arm, "round": step,
                    "predecessor": previous_file.relative_to(self.batch).as_posix(),
                    "predecessor_sha256": digest(previous_file),
                }
                frozen_write(folder / "lineage.json", run_info)
                submission = propose_abc(
                    arm, folder, previous_file.parent, task=previous_result["task_description"],
                    current_policy=policies[arm], patch_history=history[arm],
                    model=self.freeze["model"], endpoint=self.freeze["base_url"], key=self.key,
                    ffmpeg=self.freeze["ffmpeg"], failed=True,
                )
                proposal = submission["proposal"]
                usage = submission.get("usage") or {}
                if (submission["status"] == "invalid_response" and usage.get("http_status") == 200
                        and usage.get("response_model") == self.freeze["model"]
                        and self.freeze.get("invalid_candidate_action") == "retain_policy"):
                    frozen_write(folder / "deployment.json", {
                        "status": "invalid_candidate_retained_policy",
                        "request_sha256": usage["request_sha256"],
                        "response_sha256": usage["response_sha256"],
                    })
                elif submission["status"] != "complete":
                    failed_calls[arm] = f"round {step}: {submission['status']}"
                    continue
                else:
                    policies[arm] = updated_policy(policies[arm], proposal)
                history[arm].append({"iteration": step, "patch": proposal["patch"] if proposal else None})
                path = self.batch / "policies" / case["case_id"] / arm / f"r{step:02d}.json"
                frozen_write(path, policies[arm])
                _, ep_path, result = self.run_trial(case, gpu, step, arm, path, require_controls=True)
                if result["initial_state_sha256"] != case["initial_state_sha256"]:
                    raise ValueError(f"{case['case_id']} {arm} round {step} used a different initial state")
                previous[arm] = ep_path, result
                if result["success"]:
                    first_success[arm] = step
            if all(first_success[arm] is not None or arm in failed_calls for arm in "BC"):
                break
        if failed_calls:
            raise RuntimeError(f"{case['case_id']} has an incomplete branch: {failed_calls}")
        frozen_write(self.batch / "case_results" / f"{case['case_id']}.json", {
            "case_id": case["case_id"], "gpu": gpu, "first_success": first_success, "last_round": step,
        })
        print(f"{case['case_id']}: first success {first_success}", flush=True)


if __name__ == "__main__":
    main(ABCampaign, expected_retries=4)
