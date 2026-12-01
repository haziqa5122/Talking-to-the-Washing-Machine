"""Shared Edge Impulse API client for the training scripts.

The project API key is read from ~/washer/.ei_api_key (never printed). If ALL_PROXY is a
SOCKS URL (the USB tunnel, see tools/usb-tunnel.sh), the generated client's urllib3 pool is
swapped for a SOCKS pool, because edgeimpulse_api only supports http(s) proxies itself.
"""
import os, time
from pathlib import Path

import edgeimpulse_api as ei

PROJECT_ID = int(os.environ.get("EI_PROJECT_ID", 1176171))  # set EI_PROJECT_ID to your own project

# edgeimpulse-api 1.98 serializes unset `assertGpuUsagePercentage` as null, and the server
# rejects the field outright ("User cannot set assertGpuUsagePercentage"). Drop null fields.
_orig_to_dict = ei.SetKerasParameterRequest.to_dict
ei.SetKerasParameterRequest.to_dict = lambda self: {k: v for k, v in _orig_to_dict(self).items()
                                                     if v is not None}
HOST = "https://studio.edgeimpulse.com/v1"


def client() -> ei.ApiClient:
    key = (Path.home() / "washer/.ei_api_key").read_text().strip()
    cfg = ei.Configuration(host=HOST, api_key={"ApiKeyAuthentication": key})
    api = ei.ApiClient(cfg)
    proxy = os.environ.get("ALL_PROXY", "")
    if proxy.startswith("socks"):
        from urllib3.contrib.socks import SOCKSProxyManager
        api.rest_client.pool_manager = SOCKSProxyManager(proxy, num_pools=4, maxsize=4)
    return api


def wait_job(api, job_id, label="job", poll=10, timeout=6 * 3600):
    """Block until an EI job finishes; print new log lines as they arrive. Raises on failure."""
    jobs = ei.JobsApi(api)
    t0, seen = time.time(), 0
    while True:
        st = jobs.get_job_status(PROJECT_ID, job_id).job
        try:
            logs = jobs.get_jobs_logs(PROJECT_ID, job_id, limit=999).stdout or []
            new = list(reversed(logs))[seen:]
            for line in new:
                txt = (getattr(line, "data", "") or "").rstrip()
                if txt:
                    print(f"  [{label}] {txt}", flush=True)
            seen += len(new)
        except Exception:
            pass
        if st.finished:
            if not st.finished_successful:
                raise RuntimeError(f"{label} (job {job_id}) failed")
            print(f"{label}: done in {time.time() - t0:.0f}s", flush=True)
            return st
        if time.time() - t0 > timeout:
            raise TimeoutError(f"{label} (job {job_id}) still running after {timeout}s")
        time.sleep(poll)
