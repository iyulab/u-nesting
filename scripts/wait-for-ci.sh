#!/usr/bin/env bash
# Waits until CI has passed on the commit being released, and fails if it did not.
#
# A release starts on the same push as CI. Publishing cannot be undone, so it
# waits for the other platforms and the checks that run only there.
#
# Needs GH_TOKEN with `actions: read`, and GITHUB_REPOSITORY and GITHUB_SHA,
# which a workflow run sets. The waits can be shortened for a trial run.
set -euo pipefail

every="${CI_POLL_SECONDS:-20}"
limit="${CI_WAIT_SECONDS:-3600}"    # for a run to end
appear="${CI_APPEAR_SECONDS:-300}"  # for a run to exist
runs="repos/${GITHUB_REPOSITORY}/actions/workflows/ci.yml/runs?head_sha=${GITHUB_SHA}&per_page=100"

SECONDS=0
while :; do
  # One line per run: its status while it runs, its conclusion once it ended.
  if states=$(gh api "$runs" --jq '.workflow_runs[] | if .status == "completed" then .conclusion else "running" end'); then
    if grep -qx success <<<"$states"; then
      echo "CI passed on ${GITHUB_SHA}"
      exit 0
    elif [ -z "$states" ]; then
      if [ "$SECONDS" -ge "$appear" ]; then
        echo "::error::no CI run exists for ${GITHUB_SHA}; run CI on this commit, then re-run this job"
        exit 1
      fi
    elif ! grep -qx running <<<"$states"; then
      echo "::error::CI did not pass on ${GITHUB_SHA} ($(sort -u <<<"$states" | paste -sd, -)); nothing is published from it. If the failure was not the commit's, re-run CI, then this job"
      exit 1
    fi
  else
    echo "::warning::the runs could not be read; asking again"
  fi
  if [ "$SECONDS" -ge "$limit" ]; then
    echo "::error::CI on ${GITHUB_SHA} had not ended after ${limit} s; re-run this job once it has"
    exit 1
  fi
  sleep "$every"
done
