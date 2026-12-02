#!/bin/bash
# Hourly full snapshots, as run on December 1, 2026: three passes, about one hour apart.
# Run from the folder that holds code/; writes census/<UTC start time>/.
mkdir -p census
for i in 1 2 3; do
  sleep 3300
  TS=$(date -u +%Y-%m-%dT%H%MZ)
  python3 code/census.py census/$TS > census/$TS.out 2>&1
done
