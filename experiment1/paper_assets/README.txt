TATA experiment 1 paper assets
=================================

Drop the `figs/` and `tables/` folders into your Overleaf project root
(next to `main.tex`), then in your paper add:

    \input{experiments_section.tex}      % inside the body, after Theory
    ...
    \appendix
    \input{appendix_section.tex}         % inside the appendix

The .tex files reference figures with paths of the form
`figs/synth_main_headline` (no extension), which works for both PNG and PDF
includes; Overleaf will pick the PDF automatically.

Required packages in your preamble (you already have all of these in your
NeurIPS preprint preamble):

    \usepackage{graphicx}
    \usepackage{amsmath, amssymb, amsthm, mathtools}
    \usepackage{bm, bbm}
    \usepackage{booktabs}

The .tex files assume these macros from your paper preamble exist:
    \R, \E, \tr, \I, \norm{...}, \br{...}
plus the standard \citep / \cite macros from natbib.

Files in this folder
--------------------
- experiments_section.tex   : Section "Experiments" with subsection 1
                              "Synthetic active learning under outlier
                              contamination". Paste into the body.

- appendix_section.tex      : Appendix section "Synthetic experiment:
                              detailed sweeps" with all 8 robustness sweeps.
                              Paste into the appendix.

- figs/                     : 13 figures (PNG + PDF):
        synth_main_headline     1x2 prob_MAE & NLL vs n_acquired
        synth_main_full         2x3 all six metrics vs n_acquired
        synth_sweeps_headline   2x4 prob_MAE/NLL x {A1,A2,A3,B3} final
        synth_sweeps_robustness 2x2 prob_MAE/NLL x {A5, B2} final
        synth_sweeps_budget     2x2 prob_MAE/NLL x {A4a, A4b} final
        synth_appendix_A1..B3   2x2 of {prob_MAE, soft_ECE, target_trace,
                                       cumulative_outlier_ratio} per sweep

- tables/final_table_main.tex : main configuration final-round table
                                (Methods x [prob_MAE, NLL, ECE, trace,
                                 outlier_ratio]).
