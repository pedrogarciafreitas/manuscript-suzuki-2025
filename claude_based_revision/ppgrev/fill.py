"""Write a copy of revised_manuscript.tex with every TBD that the results can fill.

The original file is never modified.  What is replaced:
  * the rows between  % BEGIN-ROWS:<name>  and  % END-ROWS:<name>
  * the body rows of every results table (\\label{tab:Averages_of_...}) whose jobs are complete
  * the inline \\tbd{...} values, the seeds / hardware / software entries of Appendix A
  * the \\tbdl{...} paragraphs, by data-driven drafts (each preceded by a % AUTO-DRAFT comment)
  * the failure-mode figure placeholder, the framework figure, and a new latency figure
Anything that cannot be filled is left as it is and listed at the end, with line numbers.
"""
from __future__ import annotations

import json
import os
import re
import shutil

DRAFT = "% AUTO-DRAFT (ppgrev): generated from the results - check the wording\n"


class Filler:
    def __init__(self, text):
        self.t = text
        self.done, self.skipped = [], []

    # -------------------------------------------------------------- primitives
    def replace_literal(self, old, new, what, count_all=True):
        n = self.t.count(old)
        if n == 0:
            self.skipped.append(f"{what}: pattern not found")
            return False
        self.t = self.t.replace(old, new) if count_all else self.t.replace(old, new, 1)
        self.done.append(f"{what} ({n}x)")
        return True

    def replace_regex(self, pattern, new, what, flags=re.S):
        rx = re.compile(pattern, flags)
        n = len(rx.findall(self.t))
        if n == 0:
            self.skipped.append(f"{what}: pattern not found")
            return False
        self.t = rx.sub(lambda m: new, self.t)
        self.done.append(f"{what} ({n}x)")
        return True

    def _macro_span(self, macro, startswith, from_pos=0):
        """span of \\macro{<startswith>...} with balanced braces"""
        key = "\\" + macro + "{" + startswith
        i = self.t.find(key, from_pos)
        if i < 0:
            return None
        depth, j = 0, i + len(macro) + 1
        while j < len(self.t):
            c = self.t[j]
            if c == "\\":
                j += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i, j + 1
            j += 1
        return None

    def replace_macro(self, macro, startswith, new, what):
        sp = self._macro_span(macro, startswith)
        if sp is None:
            self.skipped.append(f"{what}: placeholder not found")
            return False
        self.t = self.t[:sp[0]] + new + self.t[sp[1]:]
        self.done.append(what)
        return True

    def rows_block(self, name, rows):
        rx = re.compile(r"(% BEGIN-ROWS:" + re.escape(name) + r"\b[^\n]*\n)(.*?)(% END-ROWS:" + re.escape(name) + r")", re.S)
        if not rx.search(self.t):
            self.skipped.append(f"rows {name}: markers not found")
            return
        self.t = rx.sub(lambda m: m.group(1) + rows.rstrip("\n") + "\n" + m.group(3), self.t)
        self.done.append(f"rows {name}")

    def table_body(self, label, rows):
        lines = self.t.split("\n")
        key = "\\label{tab:Averages_of_" + label + "}"
        idx = [i for i, l in enumerate(lines) if key in l and not l.lstrip().startswith("%")]
        if not idx:
            self.skipped.append(f"table {label}: label not found")
            return
        i = idx[0]
        mid = next((k for k in range(i, len(lines)) if lines[k].strip() == "\\midrule"), None)
        bot = next((k for k in range(mid or i, len(lines)) if lines[k].strip() == "\\bottomrule"), None)
        if mid is None or bot is None or bot - mid > 400:
            self.skipped.append(f"table {label}: tabular body not found")
            return
        lines[mid + 1:bot] = rows.rstrip("\n").split("\n")
        self.t = "\n".join(lines)
        self.done.append(f"table {label}")

    def remaining(self):
        out = []
        for n, line in enumerate(self.t.split("\n"), 1):
            s = line.lstrip()
            if s.startswith("%"):
                continue
            if re.search(r"\\tbdl?\{|\\TBD\b", line) and not s.startswith("\\newcommand"):
                out.append((n, line.strip()[:160]))
        return out


# ==================================================================
def fill(tex_path, out_path, analysis_dir, framework_figure="framework_nested.pdf", copy_figures=False):
    with open(os.path.join(analysis_dir, "values.json")) as f:
        V = json.load(f)
    with open(tex_path, encoding="utf-8") as f:
        F = Filler(f.read())
    inline, drafts, rows = V["inline"], V["drafts"], V["rows"]

    # ---------------- tables between markers
    for name in ("pooled", "paired", "ablation", "subject_errors", "condition_errors", "oversampling",
                 "resources", "app_lr"):
        if name in rows:
            F.rows_block(name, rows[name])
        else:
            F.skipped.append(f"rows {name}: results not available yet")
    if "app_lr" in rows:
        F.replace_literal(r"(derived from the byte sizes of Table~\ref{tab:Memory_of_best models}, bytes/4, for the PMix variants; 12 fewer for single projections)",
                          r"(counted on the instantiated PMix models; 12 fewer for single projections)", "app_lr caption")
    if "paired" in rows:
        F.replace_literal(r"computed on common resamples.}}", r"computed on common resamples. An asterisk marks intervals that exclude zero.}}",
                          "paired caption", count_all=False)

    # ---------------- results tables of Sections 4.1-4.3
    fam = V.get("family_tables", {})
    for label, body in fam.items():
        F.table_body(label, body)
    n_family = sum(1 for k in fam if k not in ("best models",))
    if n_family >= 20:      # 19 vision families + Non-CV
        F.replace_macro("tbdl", "Tables for all model families",
                        "% CHECK (ppgrev): the family-wise narrative of Sections 4.1-4.2 still describes the old tables;\n"
                        "% compare it with the regenerated tables (report.md lists the best projection per backbone).\n"
                        "\\blue{All tables of this section were obtained with the nested protocol of Section~\\ref{sec:split}.}",
                        "note on regenerated family tables")
    else:
        F.skipped.append(f"family tables: only {n_family}/20 complete -> note at the start of Section 4 kept")

    # ---------------- inline values
    if "kappa_wrn_pmix" in inline:
        F.replace_regex(r"\\tbd\{\$0\.910\s*\\pm\s*0\.202\$\}", inline["kappa_wrn_pmix"], "kappa WRN+PMix")
    if "kappa_tde_risec_phrase" in inline:
        F.replace_regex(r"\\tbd\{\$0\.876\\pm0\.310\$\} for TDE and RISEC", inline["kappa_tde_risec_phrase"], "kappa TDE/RISEC")
    if "lighter_phrase" in inline:
        F.replace_regex(r"reach the same Cohen's \$\\kappa\$ of \\tbd\{\$0\.834\\pm0\.326\$\}", inline["lighter_phrase"],
                        "kappa ResNet50/MNASNet")
    if "f1_prec_parenthesis" in inline:
        F.replace_literal(r"(F1 $0.971\pm0.068$ versus $0.967\pm0.078$; precision $0.972\pm0.096$ versus $0.944\pm0.130$)",
                          inline["f1_prec_parenthesis"], "F1/precision of TDE, RISEC and WRN+PMix")
    if "sd_sentence" in inline:
        F.replace_regex(r"\\blue\{The fold-wise \$\\sigma\$ of \$\\kappa\$ is lower.*?more consistent\.\}",
                        inline["sd_sentence"], "SD comparison sentence")
    if "identical_pairs_paragraph" in inline:
        F.replace_regex(r"\\blue\{Many architecturally unrelated models.*?Section~\\ref\{sec:failure\}\.\}",
                        inline["identical_pairs_paragraph"], "identical (mu, sigma) paragraph")
    F.replace_literal(r"\tbd{seeds}", inline["seeds"], "seeds (Sec. 3.4)")
    F.replace_literal(r"\tbd{confirm that undefined folds are excluded from $\mu$ and $\sigma$ and report how many}",
                      inline["undefined_folds"], "undefined folds (Sec. 3.5)")
    F.replace_literal(r"none fixed in the original code; re-run: \TBD",
                      "none fixed in the original code; re-run: " + inline["seeds_appendix"], "seeds (appendix)")
    if "hardware" in inline:
        F.replace_regex(r"Hardware & NVIDIA RTX 3090 Ti; CPU \\TBD; RAM \\TBD; OS \\TBD",
                        "Hardware & " + inline["hardware"], "hardware")
        F.replace_regex(r"Software versions & PyTorch \\TBD.*?scikit-learn \\TBD",
                        "Software versions & " + inline["software"], "software versions")
        F.replace_literal(r"n\_bins = PyTS default (8 in recent PyTS; \tbd{confirm installed version})",
                          inline["mtf_bins"], "MTF n_bins")
    else:
        F.skipped.append("hardware/software/MTF bins: run `python -m ppgrev env-report` before analyze")

    # ---------------- drafts
    def draft(key, macro, start, what, wrap=None):
        if key not in drafts:
            F.skipped.append(f"{what}: results not available yet")
            return
        txt = drafts[key] if wrap is None else wrap(drafts[key])
        F.replace_macro(macro, start, DRAFT + txt, what)

    draft("pooled", "tbdl", "Write two or three sentences after the re-run", "pooled interpretation (Sec. 4.4)")
    draft("ablation", "tbd", "Write the interpretation after the re-run", "fusion ablation interpretation (Sec. 4.5)")
    draft("failure", "tbdl", "Write the findings after the re-run", "failure-mode findings (Sec. 4.6)")
    draft("oversampling", "tbdl", "Write the finding after the re-run", "oversampling finding (Sec. 4.7)")
    if "conclusion_pooled" in drafts:
        F.replace_macro("tbdl", "the pooled out-of-fold analysis does / does not", drafts["conclusion_pooled"],
                        "conclusion: pooled analysis")
    else:
        F.skipped.append("conclusion (pooled): results not available yet")
    if "conclusion_fusion" in drafts:
        F.replace_macro("tbdl", "State the outcome of the fusion ablation", drafts["conclusion_fusion"],
                        "conclusion: fusion ablation")
    else:
        F.skipped.append("conclusion (fusion): results not available yet")

    # ---------------- figures
    figs = V.get("figures", {}) or {}
    if "failure_cases" in figs:
        F.replace_regex(r"\\fbox\{\\parbox\{0\.9\\textwidth\}\{\\centering\\vspace\{3\.5em\}\\tbdl\{Figure to be generated.*?\}\\vspace\{3\.5em\}\}\}",
                        r"\includegraphics[width=\textwidth]{failure_cases.pdf}", "failure-case figure")
    else:
        F.skipped.append("failure-case figure: not produced (needs --data-root at analyze)")
    if framework_figure:
        if F.replace_literal(r"\includegraphics[width=0.6\textwidth]{framework.png}",
                             r"\includegraphics[width=\textwidth]{" + framework_figure + "}", "framework figure"):
            F.replace_regex(r"\\caption\[The framework of the experiment\.\]\{The framework of the experiment\.[^\n]*",
                            r"\caption[The framework of the experiment.]{\blue{The framework of the experiment: the nested "
                            r"leave-one-subject-out protocol (Section~\ref{sec:split}), shown for one of the twelve outer folds. "
                            r"Dashed red arrows indicate data flow from the \acrlong{BUTPPG} dataset and solid black arrows the "
                            r"processing steps. The learning rate is selected inside each outer fold, and no recording of the outer "
                            r"test subject is used before step 3.}}",
                            "framework caption")
    if "benchmark_common" in figs and "resources" in rows:
        F.replace_macro("tbdl", "replace by the common end-to-end benchmark",
                        r"superseded by the common end-to-end benchmark of Figure~\ref{fig:latency_common}",
                        "original timing figure caption")
        new_fig = ("\n\\begin{figure}[t!]\n\\centering\n\\includegraphics[width=\\columnwidth]{benchmark_common.pdf}\n"
                   "\\caption{\\blue{End-to-end latency per recording under the common benchmark protocol "
                   "(Section~\\ref{sec:metrics}): median (dot) and inter-quartile range (line) over 500 repetitions "
                   "after 500 warm-up iterations, batch size one; open markers show the median projection time on the CPU "
                   "and the median GPU forward pass of the vision models. Hardware in \\ref{app:impl}.}}\n"
                   "\\label{fig:latency_common}\n\\end{figure}\n")
        m = re.search(r"\\label\{tab:resources\}.*?\\end\{table\*\}\n", F.t, re.S)
        if m:
            add = new_fig
            if "resources" in drafts:
                add = "\n" + DRAFT + drafts["resources"] + "\n" + new_fig
            F.t = F.t[:m.end()] + add + F.t[m.end():]
            F.done.append("latency figure + sentence (Sec. 4.8)")
    else:
        F.skipped.append("latency figure: benchmark not run yet")

    # ---------------- sentences that only described the placeholders
    F.replace_literal(r"Entries were checked against the released code; those marked TBD are not determined by the code (software versions, seeds of the re-run, selected learning rates) and must be filled in from the logs before submission.",
                      r"Entries were checked against the released code; software versions, seeds and selected learning rates are those of the re-run.",
                      "appendix introduction")
    if "resources" in rows:
        F.replace_literal(r" The storage values shown before the benchmark is run are the parameter bytes of Table~\ref{tab:Memory_of_best models} and are replaced by the serialised sizes measured by the benchmark.",
                          r" Storage is the size of the serialised model (\texttt{torch.save} of the state dictionary, or \texttt{pickle} for the 1D classifiers).",
                          "resources paragraph (storage definition)")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(F.t)
    if copy_figures:
        dst = os.path.dirname(os.path.abspath(out_path))
        for p in list(figs.values()):
            if p and os.path.exists(p):
                shutil.copy(p, dst)
        here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures_src", "framework_nested.pdf")
        if framework_figure and os.path.exists(here):
            shutil.copy(here, os.path.join(dst, framework_figure))

    print(f"written: {out_path}\n")
    print("filled:")
    for d in F.done:
        print("   +", d)
    if F.skipped:
        print("not filled:")
        for s in F.skipped:
            print("   -", s)
    rem = F.remaining()
    print(f"\n{len(rem)} line(s) still contain a TBD marker:")
    for n, l in rem:
        print(f"   line {n}: {l}")
    fails = [c for c in V.get("checks", []) if not c["ok"]]
    if fails:
        print("\nCLAIMS CONTRADICTED BY THE NEW RESULTS (rewrite these sentences by hand):")
        for c in fails:
            print("   !", c["claim"], "--", c["detail"])
    return F
