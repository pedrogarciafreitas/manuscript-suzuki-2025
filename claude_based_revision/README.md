


```bash
unzip revision.zip
pip install -r revision/requirements.txt          # plus the CUDA build of torch for your driver
export PYTHONPATH=$PWD/revision

python -m ppgrev check-data                       # expect 48 recordings / 12 subjects; read the last line
python -m ppgrev smoke                            # ~5 min test run, numbers meaningless
python -m ppgrev env-report                       # hardware and versions for Appendix A
python -m ppgrev run --set paper                  # all experiments the new tables need (GPU days, resumable)
python -m ppgrev run --set families               # optional: regenerates all 20 family tables
python -m ppgrev benchmark --set top12            # latency and memory, same method for every model
python -m ppgrev analyze                          # tables, figures, text drafts, report.md
python -m ppgrev fill --tex /path/to/revised_manuscript.tex --copy-figures
```