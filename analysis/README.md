# Analysis scripts

The scripts behind the results of the paper. The records they write are on Figshare ([doi:10.6084/m9.figshare.35203708](https://doi.org/10.6084/m9.figshare.35203708)), and `datasets.tsv` gives the accession of every dataset.

| Script | What it does |
|---|---|
| `absorbing_cells.py` | Only 30 cells, or a tenth, of a terminal population absorb the walk; one population thinned and whole sorts. |
| `absorbing_cells_analysis.py` | Residual shift, noise cost and ratios of the total error with fewer absorbing cells. |
| `approximate_search.py` | Neighbours from an approximate search with Scanpy's settings, in the full data and in every sample. |
| `approximate_search_analysis.py` | Residual shift, noise cost, neighbours found, and the total error against that of the exact search. |
| `cellrank_kernel.py` | Weights in CellRank 2's connectivity kernel: in the transitions, in the density as well, or on a graph of weighted components. |
| `cellrank_kernel_analysis.py` | Residual shift, noise cost and ratios of the total error for the three versions of the kernel weights. |
| `cellrank_kernel_choice.py` | Compares the versions of the kernel weights by their total error on the 22 earlier datasets. |
| `clonal_analysis.py` | Skill, loss of skill, intervals and the skill criterion. |
| `clonal_plan.py` | Lists the samples of the clonal study. |
| `clonal_prepare.py` | Prepares the clonal datasets: at most 12,000 cells, scored cells, clones and their fate shares. |
| `clonal_skill.py` | Brier skill of fate probabilities against clonal outcomes, corrected for the finite size of the clones. |
| `clonal_sorts_analysis.py` | Clonal skill after whole sorts, against the unthinned graph, uniform thinning and cutting to the lowest rate. |
| `clonal_sorts_spread.py` | Distance of the fate probabilities from the average fate shares after whole sorts of the clonal datasets. |
| `corrections.py` | Seven other corrections on the samples of the main study, 15-cell lists. |
| `corrections_60.py` | The other corrections with 60-cell lists. |
| `corrections_60_contrast.py` | Paired comparison of 60- and 15-cell lists for the other corrections. |
| `corrections_analysis.py` | Residual shift of the other corrections and their differences from fateweight. |
| `driver_genes.py` | Genes ranked by the correlation of their expression with a fate probability, against the ranking on the full data. |
| `engine.py` | Weighted principal components, exact neighbours, the symmetric matrix and the reversible solver used by the studies. |
| `engine_sorted.py` | The same steps in the version used for the physically sorted libraries, with a solver that reports its scaling. |
| `fate_readings.py` | Most likely fate of every scored cell in two sorted libraries, with and without weights. |
| `fate_readings_all.py` | Share of fate readings changed by weighting and by list length in 16 sorted libraries. |
| `figure1_example.py` | The real example of Figure 1: human retinal organoids after a sort that keeps 20% of the ganglion cells, without and with weights. |
| `genes_components.py` | Variable genes chosen on each sample, and 20 or 100 principal components in place of 50. |
| `genes_components_analysis.py` | Residual shift, noise cost and ratios of the total error for the choice of genes and components. |
| `genes_components_prepare.py` | The new datasets with all their detected genes, so that a sample can choose its own variable genes. |
| `gpu_solver.py` | Exact neighbours, the symmetric system and the conjugate-gradient solver on a GPU. |
| `graph_readings.py` | Functions shared by the two studies below: one graph, its walk, and the readings from it. |
| `index_sort.py` | Simulated selection on recorded surface markers. |
| `index_sort_analysis.py` | Residual shift for selection on recorded surface markers. |
| `index_sort_prepare.py` | Prepares the index-sorted dataset and its recorded surface markers. |
| `large_graphs.py` | Generates connected graphs of up to ten million points and times the search and the walk on GPU and CPU. |
| `large_graphs_analysis.py` | Collects the runs on large graphs: iterations, times, agreement of the solvers and their slopes. |
| `large_graphs_base.py` | Functions shared by the runs on large graphs. |
| `large_graphs_sources.py` | Components and neighbour distances of the two datasets from which large graphs are generated. |
| `main_study.py` | Main study, 15-cell lists: thins one terminal population at a time and computes the unweighted, uniform and weighted answers. |
| `main_study_60.py` | Main study with 60-cell lists, on the same samples. |
| `main_study_60_contrast.py` | Paired comparison of 60- and 15-cell lists in the main study. |
| `main_study_analysis.py` | Shift, noise, residual shift, noise cost, intervals and criteria of the main study. The other analyses import it. |
| `new_datasets.py` | Lists the samples of the new datasets and reads their results; the runs use the scripts of the other datasets. In its output, group A means the new datasets. |
| `new_datasets_labels.json` | Labels of the new datasets by role; read by new_datasets_prepare.py |
| `new_datasets_prepare.py` | Prepares the eleven new datasets: roles of the labels, at most 30,000 cells, 2,000 variable genes, scored cells. |
| `organogenesis_atlas.py` | Components, neighbours, matrix and walk on the organogenesis atlas. |
| `organogenesis_thinned.py` | Thinned populations and whole sorts on the organogenesis atlas at full size, with the approximate and the exact search. |
| `organogenesis_thinned_analysis.py` | Residual shift, noise cost, total error, neighbours found and running time on the organogenesis atlas. |
| `other_readings.py` | Fate, entropy, steps, composition, expression and pseudotime on the samples of the whole sorts. |
| `other_readings_analysis.py` | Share of the shift of every reading that remains with weights. |
| `placement.py` | Weights in every subset of the components, the lists and the transitions, 15-cell lists. |
| `placement_60.py` | Placement of the weights with 60-cell lists. |
| `placement_60_ties.py` | Placement with 60-cell lists: effect of tied distances between duplicate cells in one dataset. |
| `placement_analysis.py` | Residual shift of every placement and the effects of the components and of the lists. |
| `planned_sorts.py` | The same number of sequenced cells without a sort and from sorts with chosen numbers per gate. |
| `planned_sorts_analysis.py` | Errors of the rare and of all fates against unsorted cells, and the unsorted cells that a planned sort replaces. |
| `progenitors.py` | Thinned progenitors on the atlas datasets, 15-cell lists. |
| `progenitors_60.py` | Thinned progenitors with 60-cell lists. |
| `progenitors_60_contrast.py` | Paired comparison of 60- and 15-cell lists for thinned progenitors. |
| `progenitors_analysis.py` | Residual shift and criteria for thinned progenitors. |
| `progenitors_base.py` | Thins a progenitor pool, alone or with its terminal population. Shared functions and the development run. |
| `progenitors_base_analysis.py` | Readings of the development run on thinned progenitors. |
| `rate_errors.py` | Weights computed from a recorded rate that is 1/3 to 3 times the true one, on the samples of the main study. |
| `rate_errors_analysis.py` | Residual shift, noise cost and criteria for every wrong rate, and the factor that each group tolerates. |
| `readable.py` | Which thinned populations and sort designs can be read, and the samples without an answer. |
| `representations.py` | The walk on principal components, on scVI trained with and without weights in its loss, and on UCE. |
| `representations_60.py` | The representation study with 15- and 60-cell lists on the same samples and fits. |
| `representations_analysis.py` | Residual shift on each representation and the change caused by exchanging one for another. |
| `representations_uce.py` | Maps genes to UCE tokens and computes the frozen embeddings. |
| `selection.py` | Selection inside a gate on the atlas datasets, 15-cell lists. |
| `selection_60.py` | Selection inside a gate on the atlas datasets, 60-cell lists. |
| `selection_60_contrast.py` | 60- against 15-cell lists for selection inside a gate, with and without the dataset that sets the means. |
| `selection_analysis.py` | Residual shift and criteria for selection inside a gate. |
| `selection_base.py` | Selection of cell states inside a gate: 13 rules, sub-gate and fitted weights. Shared functions and the development run. |
| `selection_base_60.py` | Selection inside a gate: shared functions with 60-cell lists. |
| `selection_base_analysis.py` | Readings of the development run on selection inside a gate. |
| `shares_labels.py` | Whole sorts with weights from the shares of an unsorted sample, and with weights from wrong labels. |
| `shares_labels_analysis.py` | Residual shift, noise cost and ratios of the total error for weights from shares and from wrong labels. |
| `simulation.py` | Simulated fan of three fates: list length, population size and placement of the weights. |
| `simulation_analysis.py` | Residual shift and noise slopes of the simulation. |
| `sorted_libraries.py` | Physically sorted libraries against samples at the native shares and uniform samples of the same size. |
| `sorted_libraries_analysis.py` | Residual shift of each sorted library and the likely cause where it misses the limit. |
| `tempering.py` | Tempered weights on the atlas datasets. |
| `tempering_analysis.py` | The tempering criterion, the chosen exponents and the coverage of the intervals. |
| `tempering_base.py` | Tempered weights and intervals from random halves. Shared functions and the development run. |
| `tempering_base_analysis.py` | Readings of the development run on tempered weights. |
| `whole_sorts.py` | Simulated whole sorts: gates, designs, samples, and the answer of every recipe. |
| `whole_sorts_analysis.py` | Residual shift, noise cost, paired differences and ratios of the total error after whole sorts. |
| `whole_sorts_variants.py` | Whole sorts on the same samples: lists of 30 and 120 cells (part K), and six other corrections (part M). |
| `whole_sorts_variants_analysis.py` | Residual shift, noise cost and ratios of the total error for the other list lengths and corrections. |
