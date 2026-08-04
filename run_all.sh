#!/usr/bin/env bash
# =============================================================================
#  run_all.sh - starts every service of the discharge system in the right order
#
#  Usage:
#      ./run_all.sh            start everything
#      ./run_all.sh stop       stop everything
#      ./run_all.sh status     show which ports are listening
#
#  Logs are written to logs/<service>.log
# =============================================================================

set -u
cd "$(dirname "$0")"

PYTHON="./venv/bin/python"
STREAMLIT="./venv/bin/streamlit"
LOG_DIR="logs"
PID_FILE=".discharge_ai_pids"

SERVICES=(
  "mock_ehr:8050:$PYTHON -m discharge_ai.ehr_server.server"
  "mcp_primary:8200:$PYTHON -m discharge_ai.mcp_servers.primary_server"
  "mcp_secondary:8201:$PYTHON -m discharge_ai.mcp_servers.secondary_server"
  "extractor:8100:$PYTHON -m discharge_ai.agents.extractor"
  "validator:8101:$PYTHON -m discharge_ai.agents.validator"
  "normalizer:8102:$PYTHON -m discharge_ai.agents.normalizer"
  "monitor:8103:$PYTHON -m discharge_ai.agents.monitor"
  "summary:8104:$PYTHON -m discharge_ai.agents.summary"
  "rag_qa:8105:$PYTHON -m discharge_ai.agents.rag_qa"
  "host_ui:8083:$PYTHON -m discharge_ai.host.app"
  "dashboard:8501:$STREAMLIT run discharge_ai/dashboard/streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false"
)

port_busy() { ss -ltn 2>/dev/null | grep -q ":$1 "; }

start_all() {
  mkdir -p "$LOG_DIR"
  : > "$PID_FILE"

  for service in "${SERVICES[@]}"; do
    name="${service%%:*}"
    rest="${service#*:}"
    port="${rest%%:*}"
    command="${rest#*:}"

    if port_busy "$port"; then
      echo "  [SKIP]  $name - port $port is ALREADY IN USE."
      echo "          That process keeps running OLD code (a Streamlit page can"
      echo "          then fail with 'cannot import name ...'). Run:"
      echo "              ./run_all.sh stop   # then start again"
      continue
    fi

    echo "  [start] $name on port $port"
    $command > "$LOG_DIR/$name.log" 2>&1 &
    echo "$! $name" >> "$PID_FILE"
    sleep 3
  done

  echo
  echo "Waiting for the services to come up ..."
  sleep 6
  status_all
  echo
  echo "  Host Orchestrator UI : http://127.0.0.1:8083"
  echo "  HITL Dashboard       : http://127.0.0.1:8501"
}

stop_all() {
  # 1. the processes this script started
  if [ -f "$PID_FILE" ]; then
    while read -r pid name; do
      if kill -0 "$pid" 2>/dev/null; then
        echo "  [stop]  $name (pid $pid)"
        kill "$pid" 2>/dev/null
      fi
    done < "$PID_FILE"
    rm -f "$PID_FILE"
  fi

  # 2. anything else of this project that is still running - a service started
  #    by hand, or one that survived an earlier stop. Leaving it alive is what
  #    makes a page serve OLD code after you edit a module.
  pkill -f "discharge_ai\." 2>/dev/null
  pkill -f "streamlit run discharge_ai/dashboard/streamlit_app.py" 2>/dev/null

  # 3. wait until the ports are really free
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    still_busy=0
    for service in "${SERVICES[@]}"; do
      rest="${service#*:}"
      port_busy "${rest%%:*}" && still_busy=1
    done
    [ "$still_busy" -eq 0 ] && break
    sleep 1
  done

  if [ "$still_busy" -ne 0 ]; then
    echo "  some ports are still busy:"
    status_all | grep '\[ up \]'
  else
    echo "  all services stopped"
  fi
}

status_all() {
  for service in "${SERVICES[@]}"; do
    name="${service%%:*}"
    rest="${service#*:}"
    port="${rest%%:*}"
    if port_busy "$port"; then
      echo "  [ up ]  $name  ($port)"
    else
      echo "  [down]  $name  ($port)   -> see $LOG_DIR/$name.log"
    fi
  done
}

case "${1:-start}" in
  start)  echo "Starting the discharge system ..."; start_all ;;
  stop)   echo "Stopping the discharge system ..."; stop_all ;;
  status) status_all ;;
  *)      echo "Usage: $0 [start|stop|status]"; exit 1 ;;
esac
