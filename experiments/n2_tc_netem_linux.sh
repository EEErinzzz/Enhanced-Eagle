#!/usr/bin/env bash
# Linux-only: add egress rate limit + delay on an interface (for N2 "bandwidth sensitive").
# Run on the machine whose traffic to the API should be shaped (often your laptop
# with Linux, or a gateway VM). Requires `tc` (iproute2) and root.
#
# NOT for macOS — use Network Link Conditioner, router QoS, or run this in a Linux VM
# that routes client traffic.
#
# Usage:
#   sudo IFACE=eth0 RATE=3mbit DELAY_MS=50 ./experiments/n2_tc_netem_linux.sh apply
#   sudo IFACE=eth0 ./experiments/n2_tc_netem_linux.sh clear
#
# Tune RATE: 1mbit .. 10mbit; DELAY_MS: 0 .. 150

set -euo pipefail

IFACE="${IFACE:-eth0}"
RATE="${RATE:-3mbit}"
DELAY_MS="${DELAY_MS:-50}"
ACTION="${1:-}"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This script is for Linux only. On macOS use Network Link Conditioner or router QoS." >&2
  exit 1
fi

if [[ $EUID -ne 0 ]]; then
  echo "Run as root: sudo $0 $ACTION" >&2
  exit 1
fi

case "$ACTION" in
  apply)
    tc qdisc del dev "$IFACE" root 2>/dev/null || true
    # HTB rate limit + netem delay on child
    tc qdisc add dev "$IFACE" root handle 1: htb default 11
    tc class add dev "$IFACE" parent 1: classid 1:1 htb rate "${RATE}" ceil "${RATE}"
    tc class add dev "$IFACE" parent 1:1 classid 1:11 htb rate "${RATE}" ceil "${RATE}"
    if [[ "${DELAY_MS}" -gt 0 ]]; then
      tc qdisc add dev "$IFACE" parent 1:11 handle 20: netem delay "${DELAY_MS}ms" 5ms distribution normal
    else
      tc qdisc add dev "$IFACE" parent 1:11 handle 20: pfifo limit 1000
    fi
    echo "Applied: IFACE=$IFACE RATE=$RATE DELAY_MS=$DELAY_MS"
    tc -s qdisc show dev "$IFACE"
    ;;
  clear)
    tc qdisc del dev "$IFACE" root 2>/dev/null || true
    echo "Cleared tc on $IFACE"
    ;;
  *)
    echo "Usage: sudo $0 apply|clear" >&2
    exit 1
    ;;
esac
