#!/bin/bash
# ============================================================================
# spot_watchdog.sh - Spot Instance Termination Monitor
# ============================================================================
# Monitors for spot termination warnings and gracefully saves checkpoint
# ============================================================================

LOG_FILE="/app/logs/watchdog.log"
PYTHON_PID=""

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a $LOG_FILE
}

# Find Python training process
find_python_pid() {
    PYTHON_PID=$(pgrep -f "train_production.py" | head -1)
    if [ -n "$PYTHON_PID" ]; then
        log "Monitoring Python PID: $PYTHON_PID"
    else
        log "WARNING: Python training process not found"
    fi
}

# Check for AWS spot termination warning
check_aws_termination() {
    TERMINATION_TIME=$(curl -s http://169.254.169.254/latest/meta-data/spot/termination-time 2>/dev/null)
    
    if [ -n "$TERMINATION_TIME" ] && [ "$TERMINATION_TIME" != "404" ]; then
        log "⚠️  AWS SPOT TERMINATION WARNING detected!"
        log "Termination time: $TERMINATION_TIME"
        return 0
    fi
    return 1
}

# Check for GCP preemption notice
check_gcp_preemption() {
    PREEMPTED=$(curl -s "http://metadata.google.internal/computeMetadata/v1/instance/preempted" -H "Metadata-Flavor: Google" 2>/dev/null)
    
    if [ "$PREEMPTED" = "TRUE" ]; then
        log "⚠️  GCP PREEMPTION WARNING detected!"
        return 0
    fi
    return 1
}

# Gracefully shutdown training
graceful_shutdown() {
    log "Initiating graceful shutdown..."
    
    if [ -n "$PYTHON_PID" ]; then
        log "Sending SIGINT to Python process (PID: $PYTHON_PID)"
        kill -SIGINT $PYTHON_PID
        
        # Wait up to 60 seconds for graceful shutdown
        for i in {1..60}; do
            if ! kill -0 $PYTHON_PID 2>/dev/null; then
                log "✓ Training process saved checkpoint and exited cleanly"
                return 0
            fi
            sleep 1
        done
        
        log "WARNING: Process did not exit in time, forcing..."
        kill -SIGKILL $PYTHON_PID
    fi
}

# Main watchdog loop
log "=================================================="
log "Spot Instance Watchdog Started"
log "=================================================="

find_python_pid

while true; do
    # Check for termination warnings
    if check_aws_termination || check_gcp_preemption; then
        graceful_shutdown
        log "Exiting watchdog"
        exit 0
    fi
    
    # Re-find Python PID if it changed (e.g., after restart)
    if [ -z "$PYTHON_PID" ] || ! kill -0 $PYTHON_PID 2>/dev/null; then
        find_python_pid
    fi
    
    # Check every 5 seconds
    sleep 5
done
