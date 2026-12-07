#!/usr/bin/env bash
ssh -p 2222 -i ~/prometheus/id_rsa_prometheus -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=15 -o ServerAliveCountMax=60 -o LogLevel=ERROR researcher@localhost "$@"
