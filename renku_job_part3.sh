#!/usr/bin/env bash
# Runs run_envs_part3.py inside a RenkuLab job and saves the results with git, because a job's files are
# deleted when it ends. Every SYNC_MINUTES (default 30) and at the end it commits results/**/*.npy and
# manifest.json and pushes them. Logs are pushed once at the end (compressed).
# At start it restores the results already pushed, so a restarted job skips finished runs.
#
# Usage:  bash renku_job.sh <target> <run_envs_part3.py arguments...>
#   <target> = a branch name    -> results go to that branch of this repo (needs push access to this repo)
#            = a directory      -> another cloned repo (e.g. a second code repository in the Renku project);
#                                  results go to the branch it has checked out
# Renku job commands (repos are cloned into /home/renku/work/<repo name>/, the job starts in /home/renku/work):
#   ["bash", "RL-P46-2026/renku_job_part3.sh", "rl-p46-results", "--workers", "14", "--tag", "paper_1M"]
#   ["bash", "RL-P46-2026/renku_job_part3.sh", "part3-results", "--workers", "14", "--tag", "paper_1M"]
set -u

TARGET="$1"; shift
REPO="$(cd "$(dirname "$0")" && pwd)"
SYNC_MINUTES="${SYNC_MINUTES:-30}"

if [ -d "$TARGET/.git" ]; then
	# --- separate results repo ---
	WT="$(cd "$TARGET" && pwd)"
	BRANCH="$(git -C "$WT" rev-parse --abbrev-ref HEAD 2>/dev/null)" \
		|| { echo "$TARGET has no commits yet; create it on GitHub with a README." >&2; exit 1; }
	cd "$REPO"
	mkdir -p "$REPO/results"
	[ -d "$WT/results" ] && cp -r "$WT/results/." "$REPO/results/"   # restore finished runs
else
	# --- results branch in this repo (checked out next to the code clone) ---
	BRANCH="$TARGET"
	WT="$REPO/../results-worktree"
	cd "$REPO"
	if git fetch -q origin "+refs/heads/$BRANCH:refs/remotes/origin/$BRANCH" 2>/dev/null; then
		git worktree add -q -B "$BRANCH" "$WT" "origin/$BRANCH"
		mkdir -p "$REPO/results"
		[ -d "$WT/results" ] && cp -r "$WT/results/." "$REPO/results/"   # restore finished runs
	else
		git worktree add -q --detach "$WT"
		(cd "$WT" && git checkout -q --orphan "$BRANCH" && git rm -rq --cached . && git clean -fdxq)
	fi
fi

# Several jobs may push to the same branch, so each job only pushes the files it wrote itself (newer than
# $MARK), and its manifest and logs get a per-job name; otherwise the jobs' commits would conflict.
JOB_ID="${HOSTNAME:-job}-$(date -u +%Y%m%dT%H%M)"
MARK="$(mktemp)"   # timestamp of the job start (after the restore above)

push_results() {  # $1 = commit message
	mkdir -p "$WT/results" "$REPO/results"
	for logs in "$REPO"/results/*/logs; do
		[ -d "$logs" ] && tar -czf "$(dirname "$logs")/logs.$JOB_ID.log.tar.gz" -C "$(dirname "$logs")" logs
	done
	(cd "$REPO/results" && find . -newer "$MARK" \( -name '*.npy' -o -name '*.log.tar.gz' \) -print0 \
		| xargs -0 -r cp --parents -t "$WT/results/")
	(cd "$REPO/results" && find . -newer "$MARK" -name manifest.json) | while read -r m; do
		mkdir -p "$WT/results/$(dirname "$m")"
		cp "$REPO/results/$m" "$WT/results/$(dirname "$m")/manifest.$JOB_ID.json"
	done
	cd "$WT"
	git add -A results
	git commit -q -m "$1" >/dev/null || true   # nothing new -> nothing to commit
	for attempt in 1 2 3; do
		git pull -q --rebase origin "$BRANCH" 2>/dev/null || git rebase --abort 2>/dev/null
		git push -q origin "HEAD:refs/heads/$BRANCH" && { cd "$REPO"; return 0; }
		sleep 30
	done
	echo "WARNING: push to $BRANCH failed" >&2
	cd "$REPO"; return 1
}

# Fail early (before hours of compute) if the job can't push.
(cd "$WT" && git commit -q --allow-empty -m "Job started: run_envs_part3.py $*")
push_results "Job started" || { echo "Cannot push to $BRANCH; stopping." >&2; exit 1; }

python -u "$REPO/run_envs_part3.py" "$@" &
PID=$!
trap 'push_results "Job stopped early (SIGTERM)"; exit 143' TERM
while kill -0 "$PID" 2>/dev/null; do
	for _ in $(seq "$SYNC_MINUTES"); do kill -0 "$PID" 2>/dev/null && sleep 60; done
	kill -0 "$PID" 2>/dev/null && push_results "Results update ($(date -u +%Y-%m-%dT%H:%MZ))"
done
wait "$PID"; STATUS=$?
push_results "Job finished (run_envs_part3.py exit code $STATUS)"
exit "$STATUS"
