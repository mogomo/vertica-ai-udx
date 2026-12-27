# What the SQL tests share. Sourced. They work in the schema vai_test and drop it;
# a test that sets TEST_SCHEMA before works in that one.
#
# Connection: vsql reads VSQL_HOST, VSQL_USER, VSQL_PASSWORD and so on from the environment.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
command -v vsql >/dev/null || PATH="$PATH:/opt/vertica/bin"
FAILED=0
TEST_SCHEMA="${TEST_SCHEMA:-vai_test}"

q() { vsql -X -A -t -v ON_ERROR_STOP=1 -c "$1" 2>&1; }
result() { if [ "$1" = yes ]; then echo "ok      $2"; else echo "FAILED  $2"; FAILED=$((FAILED + 1)); fi; }
# is NAME WANTED SQL, and has NAME PART SQL for error messages
is()  { local got; got="$(q "$3")"; [ "$got" = "$2" ] && result yes "$1" || result no "$1: got '$got', not '$2'"; }
has() { local got; got="$(q "$3")"; case "$got" in *"$2"*) result yes "$1" ;; *) result no "$1: got '$got'" ;; esac; }
# cancel NAME SQL: starts a long query and stops it after 3 seconds
cancel() {
    local pid running=no start ms
    vsql -X -A -t -c "$2" >/dev/null 2>&1 &
    pid=$!
    sleep 3
    kill -0 $pid 2>/dev/null && running=yes
    start=$(date +%s%N); kill -INT $pid; wait $pid; ms=$((($(date +%s%N) - start) / 1000000))
    [ $running = yes ] && [ $ms -lt 5000 ] && result yes "$1 ends after $ms ms" || result no "$1: running $running, $ms ms"
}
finish() { if [ $FAILED = 0 ]; then echo "All $1 tests passed."; else echo "$FAILED checks FAILED"; exit 1; fi; }

if [ "$(q "SELECT COUNT(*) FROM v_catalog.schemata WHERE schema_name = '$TEST_SCHEMA'")" != 0 ]; then
    echo "The schema $TEST_SCHEMA exists or there is no connection. Drop the schema first" >&2; exit 2
fi
trap 'q "DROP SCHEMA IF EXISTS $TEST_SCHEMA CASCADE" >/dev/null' EXIT
