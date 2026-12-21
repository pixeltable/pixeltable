#!/bin/bash -e

# Runs a standardized configuration of Pixeltable stress tests for a specified duration.

USAGE="Usage: stress-tests.sh [--read-only] [--operational] <num-workers> <duration-in-seconds>"

SCRIPT_DIR=$(dirname "$0")
WORKLOAD_ARGS=""
while [[ "$1" == --* ]]; do
    case "$1" in
        --read-only)
            export PXT_STRESS_TESTS_READ_ONLY=1
            ;;
        --operational)
            WORKLOAD_ARGS="--operational"
            ;;
        *)
            echo "Unknown option: $1"
            echo "$USAGE"
            exit 1
            ;;
    esac
    shift
done

if [ -z "$2" ]; then
    echo "$USAGE"
    echo "--read-only: if specified, only Worker 0 will perform write operations."
    echo "--operational: if specified, runs the workload on operational tables with a primary key, which grow to"
    echo "    millions of rows in a long run, instead of the workload on a mix of table types."
    exit 1
fi
WORKERS="$1"
DURATION="$2"

PIXELTABLE_HOME=${PIXELTABLE_HOME:-~/.pixeltable}

# Remove the log of the previous run
rm -f "$PIXELTABLE_HOME"/logs/random-ops.log

# Drop the previous database if exists
export PIXELTABLE_DB="random_ops"
if [ -d "$PIXELTABLE_HOME" ]; then
    echo "Cleaning $PIXELTABLE_DB postgres DB ..."
    POSTGRES_BIN_PATH=$(python -c 'import sys; from pixeltable_pgserver.utils import POSTGRES_VERSIONS, TARGET_POSTGRES_VERSION; sys.stdout.write(str(POSTGRES_VERSIONS[TARGET_POSTGRES_VERSION]))')
    PIXELTABLE_URL="postgresql://postgres:@/postgres?host=$PIXELTABLE_HOME/pgdata"
    "$POSTGRES_BIN_PATH/psql" "$PIXELTABLE_URL" -U postgres -c "DROP DATABASE IF EXISTS $PIXELTABLE_DB;"
fi

echo "Running random-ops ($WORKERS workers for $DURATION seconds) ..."
if [ -n "$PXT_STRESS_TESTS_READ_ONLY" ]; then
    echo "Read-only mode enabled: only Worker 0 will perform write operations."
    # In read-only mode, all operations are enabled.
    python -u -m tool.random_ops $WORKLOAD_ARGS "$WORKERS" "$DURATION" --read-only-workers $(( WORKERS - 1 ))
else
    # In read/write mode, we disable certain operations and data types that have known concurrency bugs.
    python -u -m tool.random_ops $WORKLOAD_ARGS "$WORKERS" "$DURATION" -Drandom_img_freq=0 -Drandom_json_freq=0 -Drandom_array_freq=0
fi
