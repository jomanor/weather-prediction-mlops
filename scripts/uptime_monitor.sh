#!/usr/bin/env bash
# Uptime monitor for the public API (repo-local, no external account).
#
# Probes ``/api/v1/health`` (liveness), ``/api/v1/health/ready`` (Mongo
# readiness), and ``/api/v1/models?slim=1`` (a real compact data read) with
# compressed curl, then keeps exactly ONE GitHub issue in sync, matched by
# title. On failure it opens the issue (or updates its body when it already
# exists); on recovery it comments and closes it.
#
# Exit status: probe failure is still a green run -- the issue is the signal.
# A non-zero exit means the *monitor* is broken (missing token/repository, the
# GitHub API is unreachable, or the token cannot write issues): investigate the
# monitor, not the API.
#
# Environment:
#   UPTIME_BASE_URL            default https://weather-prediction-mlops.onrender.com
#   UPTIME_TIMEOUT_SECONDS     per-request curl timeout (default 60; Render free
#                              tier cold starts take ~30-60 s)
#   UPTIME_ATTEMPTS            probe attempts per endpoint (default 2)
#   UPTIME_RETRY_SLEEP_SECONDS sleep between attempts (default 10)
#   UPTIME_ISSUE_TITLE         rolling issue title (dedupe key)
#   GITHUB_TOKEN               repository token (the workflow's default token)
#   GITHUB_REPOSITORY          owner/repo
#   DRY_RUN=1                  select the action but call no GitHub write API
#   UPTIME_DRY_OPEN_ISSUE      simulate an open issue number in a dry run
#   UPTIME_ISSUES_FILE         read the open-issues payload from a fixture
#                              (dry-run/testing only)
#
# Local rehearsal:
#   DRY_RUN=1 bash scripts/uptime_monitor.sh                          # healthy path
#   DRY_RUN=1 UPTIME_BASE_URL=http://127.0.0.1:8089 bash ...          # failure path
#   DRY_RUN=1 UPTIME_DRY_OPEN_ISSUE=42 UPTIME_BASE_URL=... bash ...   # recovery path
set -uo pipefail

BASE_URL=${UPTIME_BASE_URL:-https://weather-prediction-mlops.onrender.com}
TIMEOUT=${UPTIME_TIMEOUT_SECONDS:-60}
ATTEMPTS=${UPTIME_ATTEMPTS:-2}
RETRY_SLEEP=${UPTIME_RETRY_SLEEP_SECONDS:-10}
ISSUE_TITLE=${UPTIME_ISSUE_TITLE:-Uptime probe failing: weather-prediction-mlops}
API_URL=${GITHUB_API_URL:-https://api.github.com}
REPO=${GITHUB_REPOSITORY:-}
TOKEN=${GITHUB_TOKEN:-}
RUN_URL="${GITHUB_SERVER_URL:-https://github.com}/${REPO}/actions/runs/${GITHUB_RUN_ID:-unknown}"
DRY_RUN=${DRY_RUN:-0}
DRY_OPEN_ISSUE=${UPTIME_DRY_OPEN_ISSUE:-}
ISSUES_FILE=${UPTIME_ISSUES_FILE:-}

WORKDIR=$(mktemp -d)
trap 'rm -rf "$WORKDIR"' EXIT

PROBE_SUMMARY=""

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

json_escape() {
    local text=$1
    text=${text//\\/\\\\}
    text=${text//\"/\\\"}
    text=${text//$'\t'/\\t}
    text=${text//$'\r'/}
    text=${text//$'\n'/\\n}
    printf '%s' "$text"
}

# probe <label> <path> <required-json-fragment>
#
# A probe passes only on HTTP 200 *and* the expected JSON fragment in the body:
# a proxy or an HTML error page answering 200 must not look healthy. The body
# file is rewritten on every attempt so a stale success cannot be read back.
probe() {
    local label=$1 path=$2 needle=$3
    local attempt=1 http curl_rc=0 err=""

    while :; do
        curl_rc=0
        http=$(curl -sS --compressed --max-time "$TIMEOUT" -o "$WORKDIR/body" -w '%{http_code}' \
            "$BASE_URL$path" 2>"$WORKDIR/err") || curl_rc=$?
        http=${http:-000}
        err=$(tr '\n' ' ' <"$WORKDIR/err" | cut -c1-200)

        if [ "$curl_rc" -eq 0 ] && [ "$http" = "200" ] && [ -s "$WORKDIR/body" ] &&
            grep -q -- "$needle" "$WORKDIR/body"; then
            log "OK   $label $BASE_URL$path -> HTTP 200"
            PROBE_SUMMARY+="- OK: $label -> HTTP 200 ($BASE_URL$path)"$'\n'
            return 0
        fi

        if [ "$attempt" -ge "$ATTEMPTS" ]; then
            break
        fi
        log "retry $label: HTTP $http (curl $curl_rc) ${err}"
        attempt=$((attempt + 1))
        sleep "$RETRY_SLEEP"
    done

    log "FAIL $label $BASE_URL$path -> HTTP $http (curl $curl_rc)${err:+ $err}"
    PROBE_SUMMARY+="- FAIL: $label -> HTTP $http (curl exit $curl_rc)${err:+ $err}"$'\n'
    return 1
}

# gh_call <METHOD> <PATH> [JSON body]
#
# Retries transport errors, 5xx, 403 and 429 (secondary rate limits); other 4xx
# are answers, not transient faults. Returns non-zero after the last attempt.
gh_call() {
    local method=$1 path=$2 data=${3:-}
    local attempt=1 http curl_rc=0

    while :; do
        curl_rc=0
        if [ -n "$data" ]; then
            http=$(curl -sS --max-time 30 -o "$WORKDIR/gh_body" -w '%{http_code}' \
                -X "$method" \
                -H "Authorization: Bearer $TOKEN" \
                -H "Accept: application/vnd.github+json" \
                -H "X-GitHub-Api-Version: 2022-11-28" \
                -H "Content-Type: application/json" \
                --data-binary "$data" \
                "$API_URL$path") || curl_rc=$?
        else
            http=$(curl -sS --max-time 30 -o "$WORKDIR/gh_body" -w '%{http_code}' \
                -X "$method" \
                -H "Authorization: Bearer $TOKEN" \
                -H "Accept: application/vnd.github+json" \
                -H "X-GitHub-Api-Version: 2022-11-28" \
                "$API_URL$path") || curl_rc=$?
        fi
        http=${http:-000}

        case "$http" in
            2*) return 0 ;;
        esac

        local transient=0
        case "$http" in
            000 | 403 | 429 | 5*) transient=1 ;;
        esac
        if [ "$transient" -eq 0 ] || [ "$attempt" -ge 3 ]; then
            log "GitHub API $method $path failed: HTTP $http (curl $curl_rc) $(head -c 300 "$WORKDIR/gh_body" 2>/dev/null)"
            return 1
        fi
        log "retry GitHub API $method $path: HTTP $http"
        attempt=$((attempt + 1))
        sleep 5
    done
}

# The compacted title is the match key. GitHub returns pretty-printed JSON; after
# stripping whitespace every issue object reads ``"number":N,"title":"...","``, so
# the number immediately precedes the title. The title is regex-escaped because
# it comes from the environment.
issue_number_from_payload() {
    local payload_file=$1 title_regex
    title_regex=$(printf '%s' "$ISSUE_TITLE" | tr -d ' \t\r\n' |
        sed 's/[][\\.^$*+?(){}|]/\\&/g')
    tr -d ' \t\r\n' <"$payload_file" |
        grep -oE "\"number\":[0-9]+,\"title\":\"$title_regex\"" |
        head -n 1 |
        sed -E 's/^"number":([0-9]+),.*/\1/'
}

# Echoes the open issue number, nothing when absent; returns 2 on a network/API
# failure so the caller can distinguish "no issue" from "could not check".
# Paginated (100/page, max 3 pages): the rolling issue is not guaranteed to be
# on the first page in a busy repository, and a second issue would split the
# signal. Stops on a short page.
open_issue_number() {
    local page=1 total number

    if [ "$DRY_RUN" = "1" ] && [ -z "$ISSUES_FILE" ]; then
        printf '%s' "$DRY_OPEN_ISSUE"
        return 0
    fi
    if [ -n "$ISSUES_FILE" ]; then
        cp "$ISSUES_FILE" "$WORKDIR/issues.json"
        issue_number_from_payload "$WORKDIR/issues.json"
        return 0
    fi

    while [ "$page" -le 3 ]; do
        gh_call GET "/repos/$REPO/issues?state=open&per_page=100&page=$page" || return 2
        cp "$WORKDIR/gh_body" "$WORKDIR/issues.json"
        number=$(issue_number_from_payload "$WORKDIR/issues.json")
        if [ -n "$number" ]; then
            printf '%s' "$number"
            return 0
        fi
        total=$(tr -d ' \t\r\n' <"$WORKDIR/issues.json" | grep -o '"number":' | wc -l)
        if [ "$total" -lt 100 ]; then
            return 0
        fi
        page=$((page + 1))
    done
    return 0
}

build_body() {
    local state=$1
    printf 'Uptime probe **%s** for `%s` at %s.\n\n' \
        "$state" "$BASE_URL" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'Workflow run: %s\n\n' "$RUN_URL"
    printf 'Probes (timeout %ss, up to %s attempts):\n%s' \
        "$TIMEOUT" "$ATTEMPTS" "$PROBE_SUMMARY"
}

report_failure() {
    local number=${1:-} body data
    body=$(json_escape "$(build_body failing)")
    if [ -n "$number" ]; then
        data=$(printf '{"body":"%s"}' "$body")
        if [ "$DRY_RUN" = "1" ]; then
            log "[dry-run] would update the body of open issue #$number"
            return 0
        fi
        gh_call PATCH "/repos/$REPO/issues/$number" "$data" || return 1
        log "updated the body of open issue #$number"
        return 0
    fi

    data=$(printf '{"title":"%s","body":"%s"}' "$(json_escape "$ISSUE_TITLE")" "$body")
    if [ "$DRY_RUN" = "1" ]; then
        log "[dry-run] would open issue '$ISSUE_TITLE'"
        return 0
    fi
    gh_call POST "/repos/$REPO/issues" "$data" || return 1
    log "opened issue '$ISSUE_TITLE'"
}

report_recovery() {
    local number=$1 body data
    body=$(json_escape "$(build_body recovered)")
    data=$(printf '{"body":"%s"}' "$body")
    if [ "$DRY_RUN" = "1" ]; then
        log "[dry-run] would comment on #$number and close it"
        return 0
    fi
    gh_call POST "/repos/$REPO/issues/$number/comments" "$data" || return 1
    gh_call PATCH "/repos/$REPO/issues/$number" '{"state":"closed"}' || return 1
    log "commented on and closed issue #$number"
}

main() {
    if [ "$DRY_RUN" != "1" ] && { [ -z "$TOKEN" ] || [ -z "$REPO" ]; }; then
        log "GITHUB_TOKEN and GITHUB_REPOSITORY are required (or set DRY_RUN=1)"
        return 2
    fi

    local healthy=1
    probe health /api/v1/health '"status":"ok"' || healthy=0
    probe ready /api/v1/health/ready '"status":"ok"' || healthy=0
    probe models '/api/v1/models?slim=1' '"count":' || healthy=0

    local number
    number=$(open_issue_number)
    local lookup=$?
    if [ "$lookup" -ne 0 ]; then
        log "could not list open issues; monitor is broken"
        return 1
    fi

    if [ "$healthy" -eq 1 ]; then
        if [ -n "$number" ]; then
            report_recovery "$number" || return 1
        else
            log "API healthy; no open uptime issue"
        fi
    else
        report_failure "$number" || return 1
    fi
    return 0
}

main "$@"
