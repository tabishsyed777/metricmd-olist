# MetricMD · Olist backend operations

Run a single process per artifact directory. The injection lock is process-local. Store artifacts privately. Check data freshness and snapshot the directory before rebuilding reports.

For private operation, set `METRICMD_ENV=production` and inject `METRICMD_OPERATOR_PASSWORD` from a secret store. Generate a unique random password of at least 32 characters. Use HTTP Basic with username `operator` behind a trusted HTTPS proxy that preserves the host and scheme. Restrict direct access to the upstream and authenticate health probes. Local mode without a password is unauthenticated and must stay on loopback. This is a single-operator control, without per-user roles.

## Release checks

Run the repository test suite on an isolated staging copy. Confirm startup with the intended environment, exercise the changed path and inspect logs for failures. Record the deployed revision and monitor errors, latency and storage usage. Keep the public sample site separate from private data.

## Recovery

Stop new writes, preserve logs and snapshot persistent state. Restore the previous application revision and configuration in staging. Reconcile writes since the snapshot before restoring data or accepting traffic. Verify the original failing case before retrying the release.
