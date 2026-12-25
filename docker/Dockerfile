# Chorus-64 on top of the published vLLM-Moet image for DeepSeek-V4.1-Flash (sm_120).
FROM ghcr.io/kacper-daftcode/vllm-moet:dsv41-r43@sha256:7d4d00d2fed4768efae7edc5ea3df982f141e0bf10f5a8da6944a3a4a75de713

# 1. Fail loudly when a peer GPU hangs, then rebuild that one extension.
COPY trap_on_timeout.py /tmp/trap_on_timeout.py
RUN python3 /tmp/trap_on_timeout.py /opt/vllm-moet/dsv41_sm120/p2p_ar/p2p_allreduce_sm120.cu \
 && python3 -c "import sys; sys.path.insert(0, '/opt/vllm-moet/dsv41_sm120/p2p_ar'); import p2p_allreduce_sm120 as m; assert hasattr(m._build(), 'all_reduce_twoshot')" \
 && test -n "$(find /opt/vllm-moet/torch_extensions/p2p_allreduce_sm120 -maxdepth 1 -name 'p2p_allreduce_sm120*.so' -newer /opt/vllm-moet/dsv41_sm120/p2p_ar/p2p_allreduce_sm120.cu)" \
 && rm /tmp/trap_on_timeout.py

# 2. The adaptive draft width. install.py checks the scheduler's sha256 first and refuses any other version.
COPY feedback.py /usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/feedback.py
COPY install.py /tmp/install_fb.py
RUN python3 /tmp/install_fb.py && rm -f /tmp/install_fb.py
