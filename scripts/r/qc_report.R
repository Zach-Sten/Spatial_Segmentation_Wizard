#!/usr/bin/env Rscript
# qc_report.R — Generate QC PDF pages for one sample.
#
# Usage:
#   Rscript qc_report.R <comparison_csv> <qc_dir> <qc_page_pdf> <sample_id>
#                       <morpho_page_pdf> <celltype_page_pdf> [<cv_metrics_json>]
#                       [<runtime_csv> <runtime_page_pdf>]   (either may be "" to skip)
#
# The CSVs run_qc.py merges across methods (morpho.csv, segger_mecr.csv, etc.,
# each with a `method` column) are auto-discovered from qc_dir if present — segger pages are only generated when those files exist.

suppressPackageStartupMessages({
    library(ggplot2)
    library(dplyr)
    library(Matrix)
    library(patchwork)
    library(jsonlite)
})

args              <- commandArgs(trailingOnly = TRUE)
comparison        <- read.csv(args[1])
coords_dir        <- args[2]
qc_page_pdf       <- args[3]
sample_id         <- args[4]
morpho_page_pdf   <- args[5]
celltype_page_pdf <- args[6]

# ── CV metrics label (optional arg[7]) ──────────────────────────────────────
cv_label <- ""
if (length(args) >= 7 && file.exists(args[7])) {
    cv <- tryCatch(fromJSON(args[7]), error = function(e) NULL)
    if (!is.null(cv)) {
        features <- if (isTRUE(cv$use_rank)) "rank counts" else "raw counts"
        cv_label <- sprintf(
            "CV (%s): Accuracy=%.1f%%  Bal.Acc=%.1f%%  Macro-F1=%.1f%%",
            features,
            cv$accuracy          * 100,
            cv$balanced_accuracy * 100,
            cv$f1_macro          * 100
        )
    }
}

# ── Shared helpers ──────────────────────────────────────────────────────────────

# Preserve CSV row order in all plots (xenium first, then reseg methods)
method_levels <- comparison$method
comparison$method <- factor(comparison$method, levels = method_levels)

# ── Style ───────────────────────────────────────────────────────────────────────
# Heavy type, solid marks, sand bands behind every other method.
ink <- "#2B2B2B"; sand <- "#DDD3BD"
font <- "Helvetica"

palette_base <- c("#3d5941", "#D17A00", "#0B5C63", "#A23B72", "#ca562c", "#778868", "#edbb8a",
                  "#5B7FA6", "#d9c97a", "#7A4E7E", "#b5b991", "#8C3B2A", "#6FA8A0", "#2B2B2B")
tint <- vapply(palette_base, function(col) colorRampPalette(c(col, "white"))(20)[10], "")
palette_all <- unname(c(palette_base, tint, vapply(palette_base, function(col)
    colorRampPalette(c(col, "black"))(20)[8], "")))
method_colors <- setNames(palette_all[seq_along(method_levels)], as.character(method_levels))
fill_scale  <- scale_fill_manual(values  = method_colors)
color_scale <- scale_color_manual(values = method_colors)

base_theme <- theme_minimal(base_size = 9, base_family = font) +
    theme(panel.grid = element_blank(),
          axis.text = element_text(colour = ink, face = "bold", size = 7),
          axis.title = element_text(face = "bold"),
          plot.title = element_text(face = "bold", size = 11))

page_theme <- theme(
    plot.title    = element_text(family = font, size = 13, face = "bold"),
    plot.subtitle = element_text(family = font, size = 9, color = "gray40"))

tt <- base_theme +
    theme(legend.position = "none",
          axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5))

# keys sit along the bottom, two rows at most, centred on the whole plot
key_theme <- theme(legend.position = "bottom", legend.title = element_blank(),
                   legend.text = element_text(size = 7, family = font),
                   legend.key.size = unit(0.35, "cm"))
if (packageVersion("ggplot2") >= "3.5.0") key_theme <- key_theme + theme(legend.location = "plot")

# alternating sand bands behind every other method
bands <- function() {
    odd <- seq(1, length(method_levels), 2)
    list(scale_x_discrete(drop = FALSE),
         annotate("rect", xmin = odd - 0.5, xmax = odd + 0.5, ymin = -Inf, ymax = Inf,
                  fill = sand, alpha = 0.35))
}

# box and whisker marks
boxes_layer <- function() {
    geom_boxplot(outlier.shape = NA, linewidth = 0.5, colour = ink, width = 0.8, show.legend = FALSE)
}

# one bar per method, with the value written above it
method_bars <- function(df, column, labels, title, ylab, top) {
    ggplot(df, aes(x = method, y = .data[[column]], fill = method)) +
        bands() + geom_col(width = 0.85) +
        geom_text(aes(label = labels), angle = 90, hjust = -0.1, size = 2.4, family = font) +
        scale_y_continuous(limits = c(0, top), expand = expansion(mult = c(0, 0))) +
        labs(title = title, x = "Method", y = ylab) + fill_scale + tt
}


# ── Page 1: CellSPA summary ─────────────────────────────────────────────────────

# Per-cell count distributions
all_cells <- list()
for (method in as.character(method_levels)) {
    counts_path <- file.path(coords_dir, sprintf("counts_%s.mtx", method))
    if (!file.exists(counts_path)) next
    counts <- readMM(counts_path)
    all_cells[[method]] <- data.frame(
        method       = method,
        total_counts = colSums(counts),
        n_genes      = colSums(counts > 0)
    )
}
cells_df <- bind_rows(all_cells)
cells_df$method <- factor(cells_df$method, levels = method_levels)

p_ncells <- method_bars(comparison, "n_cells", format(comparison$n_cells, big.mark = ",", trim = TRUE),
                        "Cells Detected", "# Cells", max(comparison$n_cells) * 1.25)

p_pct <- NULL
if ("pct_transcripts_captured" %in% colnames(comparison)) {
    p_pct <- method_bars(comparison, "pct_transcripts_captured",
                         sprintf("%.1f%%", comparison$pct_transcripts_captured),
                         "% Transcripts Captured", "% Captured", 122)
}

p_counts <- ggplot(cells_df, aes(x = method, y = total_counts, fill = method)) +
    bands() + boxes_layer() +
    coord_cartesian(ylim = c(0, quantile(cells_df$total_counts, 0.99, na.rm = TRUE))) +
    labs(title = "Counts / Cell", x = "Method", y = "Total Counts") +
    fill_scale + tt

p_genes <- ggplot(cells_df, aes(x = method, y = n_genes, fill = method)) +
    bands() + boxes_layer() +
    coord_cartesian(ylim = c(0, quantile(cells_df$n_genes, 0.99, na.rm = TRUE))) +
    labs(title = "Unique Genes / Cell", x = "Method", y = "# Unique Genes") +
    fill_scale + tt

# One method's rows of a merged <name>.csv; NULL if there are none
read_family <- function(name, method) {
    path <- file.path(coords_dir, paste0(name, ".csv"))
    if (!file.exists(path)) return(NULL)
    df <- read.csv(path, stringsAsFactors = FALSE)
    df <- df[df$method == method, , drop = FALSE]
    if (nrow(df) == 0) NULL else df
}

morpho_titles <- c(cell_area = "Cell area", elongation = "Elongation", circularity = "Circularity",
                   compactness = "Compactness", eccentricity = "Eccentricity", solidity = "Solidity",
                   convexity = "Convexity", density = "Density", nuclear_ratio = "Nuclear ratio")
morpho_units <- list(cell_area = expression(Area ~ (mu * m^2)), elongation = "Major / minor axis",
                     circularity = "Score (1 = circle)", compactness = "Score (1 = circle)",
                     eccentricity = "0 = circle, 1 = line", solidity = "Area / convex hull area",
                     convexity = "Hull perimeter / perimeter", density = "Area / bounding box area",
                     nuclear_ratio = "Nucleus area / cell area")

# Load morpho CSVs (needed for nucleus metric on page 1 and morpho page)
morpho_metrics <- c("cell_area", "elongation", "circularity", "compactness",
                    "eccentricity", "solidity", "convexity", "density", "nuclear_ratio")

all_morpho <- list()
for (method in as.character(method_levels)) {
    df <- read_family("morpho", method)
    if (is.null(df)) next
    df$cell_id <- as.character(df$cell_id)   # ensure string for bind_rows compatibility
    df$method <- as.character(method)
    all_morpho[[method]] <- df
}

# % cells without nucleus → top row
if (length(all_morpho) > 0 && "nuclear_ratio" %in% colnames(bind_rows(all_morpho))) {
    nuc_stats <- bind_rows(lapply(all_morpho, function(df) {
        data.frame(
            method         = df$method[1],
            pct_no_nucleus = if ("nuclear_ratio" %in% colnames(df))
                                 100 * sum(is.na(df$nuclear_ratio)) / nrow(df)
                             else NA_real_
        )
    }))
    comparison <- left_join(comparison, nuc_stats, by = "method")
    comparison$method <- factor(comparison$method, levels = method_levels)   # join drops the order
}

p_no_nucleus <- NULL
if ("pct_no_nucleus" %in% colnames(comparison) && any(!is.na(comparison$pct_no_nucleus))) {
    p_no_nucleus <- method_bars(comparison, "pct_no_nucleus", sprintf("%.1f%%", comparison$pct_no_nucleus),
                                "% Cells Without Nucleus", "% Cells", 122)
}

top_row <- if (!is.null(p_pct) && !is.null(p_no_nucleus)) {
    p_ncells | p_pct | p_no_nucleus
} else if (!is.null(p_pct)) {
    p_ncells | p_pct
} else if (!is.null(p_no_nucleus)) {
    p_ncells | p_no_nucleus
} else {
    p_ncells
}
bottom_row <- p_counts | p_genes

page1 <- (plot_spacer() / top_row / bottom_row) +
    plot_layout(heights = c(0.05, 1, 1)) +
    plot_annotation(
        title = sprintf("Segmentation QC Report — %s", sample_id),
        theme = page_theme
    )

pdf(qc_page_pdf, width = 8.5, height = 11)
    print(page1)
dev.off()
cat(sprintf("[INFO] QC page saved: %s\n", qc_page_pdf))


# ── Runtime page: wall time and peak memory, nuclear and whole cell apart ───────

runtime_csv <- if (length(args) >= 8) args[8] else ""
if (nzchar(runtime_csv) && file.exists(runtime_csv) && length(args) >= 9) {
    rt <- read.csv(runtime_csv)
    rt$group  <- factor(rt$group, levels = c("Nuclear", "Whole cell"))
    rt$sample <- factor(rt$sample, levels = unique(rt$sample))
    longest   <- tapply(rt$wall_min, rt$method, max)
    rt$method <- factor(rt$method, levels = names(sort(longest, decreasing = TRUE)))
    sample_fill <- scale_fill_manual(values = setNames(
        c("#D17A00", "#0B5C63", "#A23B72", "#5B7FA6", "#778868", "#8C3B2A")[seq_along(levels(rt$sample))],
        levels(rt$sample)))

    runtime_bars <- function(column, ylab, title, fmt) {
        d <- rt; d$v <- d[[column]]
        d$lab <- ifelse(is.na(d$v), "not recorded", fmt(d$v))
        d$v[is.na(d$v)] <- 0
        ggplot(d, aes(x = method, y = v, fill = sample)) +
            geom_col(width = 0.8, position = position_dodge2(preserve = "single")) +
            geom_text(aes(label = lab), position = position_dodge2(width = 0.8, preserve = "single"),
                      hjust = -0.1, size = 2.2, family = font) +
            coord_flip() +
            scale_x_discrete(limits = rev) +
            scale_y_continuous(expand = expansion(mult = c(0, 0.3))) +
            facet_grid(group ~ ., scales = "free_y", space = "free_y") +
            sample_fill + labs(title = title, x = NULL, y = ylab) +
            base_theme + theme(legend.position = "none",
                               strip.text.y = element_text(face = "bold", size = 9, angle = 0))
    }
    fmt_time <- function(m) ifelse(m >= 120, sprintf("%.1f h", m / 60), sprintf("%.0f min", m))
    p_time <- runtime_bars("wall_min", "Wall time (minutes)", "Wall time per method", fmt_time)
    p_mem  <- runtime_bars("peak_mem_gib", "Peak memory (GiB)", "Peak memory per method",
                           function(g) sprintf("%.0f GiB", g))
    runtime_page <- (p_time / p_mem) +
        plot_layout(guides = "collect") &
        theme(legend.position = "bottom", legend.title = element_blank(),
              legend.text = element_text(size = 7, family = font),
              legend.key.size = unit(0.35, "cm"))
    runtime_page <- runtime_page +
        plot_annotation(
            title    = sprintf("Compute - %s", sample_id),
            subtitle = paste0(sprintf("Samples submitted and run (%d):\n", nlevels(rt$sample)),
                              paste0("  ", levels(rt$sample), collapse = "\n"),
                              "\nWall time summed over a method's jobs; memory is the largest of those jobs. ",
                              "ComSeg counts the merge job only."),
            theme    = page_theme)
    pdf(args[9], width = 8.5, height = 11)
        print(runtime_page)
    dev.off()
    cat(sprintf("[INFO] Runtime page saved: %s\n", args[9]))
}


# ── Page 2: Morphological metrics ───────────────────────────────────────────────

if (length(all_morpho) > 0) {
    morpho_df <- bind_rows(all_morpho)
    morpho_df$method <- factor(morpho_df$method, levels = method_levels)
    available_morpho <- intersect(morpho_metrics, colnames(morpho_df))

    if (length(available_morpho) > 0) {
        morpho_long <- bind_rows(lapply(available_morpho, function(m) {
            data.frame(method = morpho_df$method, metric = m, value = morpho_df[[m]])
        })) %>%
            filter(is.finite(value))

        p_morpho_plots <- lapply(available_morpho, function(m) {
            sub_df <- morpho_long[morpho_long$metric == m, ]
            q99 <- quantile(sub_df$value, 0.99, na.rm = TRUE)
            ggplot(sub_df, aes(x = method, y = value, fill = method)) +
                bands() + boxes_layer() +
                coord_cartesian(ylim = c(0, q99)) +
                labs(title = morpho_titles[[m]], x = "Method", y = morpho_units[[m]]) +
                fill_scale + tt +
                theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5))
        })

        morpho_page <- (plot_spacer() / wrap_plots(p_morpho_plots, ncol = 3) / plot_spacer()) +
            plot_layout(heights = c(0.02, 1, 0.02)) +
            plot_annotation(
                title    = "Morphological Metrics",
                subtitle = "Per-cell distributions computed from segmentation boundary geometry",
                theme    = page_theme
            )
        pdf(morpho_page_pdf, width = 8.5, height = 11)
            print(morpho_page)
        dev.off()
        cat(sprintf("[INFO] Morpho page saved: %s\n", morpho_page_pdf))
    }
}


# ── Page 3: Cell type annotations ───────────────────────────────────────────────

all_annot <- list()
for (method in as.character(method_levels)) {
    df <- read_family("annotations", method)
    if (is.null(df)) next
    if (!"pred_cell_type" %in% colnames(df)) next
    df$cell_id <- as.character(df$cell_id)
    df$method  <- as.character(method)
    all_annot[[method]] <- df
}
has_annotations <- length(all_annot) > 0

if (has_annotations) {
    annot_df <- bind_rows(all_annot)
    annot_df$method <- factor(annot_df$method, levels = method_levels)
    ct_order <- annot_df %>%
        group_by(pred_cell_type) %>%
        summarise(med = median(pred_confidence, na.rm = TRUE), .groups = "drop") %>%
        arrange(desc(med)) %>%
        pull(pred_cell_type)
    annot_df$pred_cell_type <- factor(annot_df$pred_cell_type, levels = ct_order)

    comp_df <- annot_df %>%
        group_by(method, pred_cell_type) %>%
        summarise(n = n(), .groups = "drop") %>%
        group_by(method) %>%
        mutate(pct = 100 * n / sum(n)) %>%
        ungroup()

    p_comp_pct <- ggplot(comp_df, aes(x = method, y = pct, fill = pred_cell_type)) +
        geom_col(width = 0.85) +
        scale_fill_manual(values = palette_all) +
        labs(title = "Cell Type Composition (%)", x = "Method", y = "% Cells") +
        guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
        base_theme +
        key_theme +
        theme(legend.text       = element_text(size = 5.8, family = font),
              legend.key.size   = unit(0.22, "cm"),
              legend.key.spacing.x = unit(0.04, "cm"),
              axis.text.x       = element_text(angle = 90, hjust = 1, vjust = 0.5))

    # Cell types along x, most numerous first
    ct_total <- comp_df %>%
        group_by(pred_cell_type) %>%
        summarise(total = sum(n), .groups = "drop") %>%
        arrange(desc(total))
    comp_df$pred_cell_type <- factor(comp_df$pred_cell_type, levels = ct_total$pred_cell_type)

    # One rare-vs-common outlier would flatten every other bar, so break the y axis
    # at the biggest jump (over 1.5x) between the cell types' largest counts.
    peaks <- sort(tapply(comp_df$n, comp_df$pred_cell_type, max), decreasing = TRUE)
    peaks <- peaks[is.finite(peaks)]
    jump  <- head(peaks, -1) / tail(peaks, -1)
    jump  <- jump[seq_len(min(3, length(jump)))]
    cut_at <- if (length(jump) && max(jump) > 1.5) unname(peaks[which.max(jump) + 1]) * 1.1 else NA

    counts_plot <- function(ylim) {
        ggplot(comp_df, aes(x = pred_cell_type, y = n, fill = method)) +
            geom_col(position = position_dodge2(preserve = "single", padding = 0), width = 0.85) +
            fill_scale +
            coord_cartesian(ylim = ylim, expand = FALSE) +
            labs(x = "Cell type", y = "# Cells") +
            guides(fill = guide_legend(nrow = 2)) +
            base_theme +
            key_theme +
            theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5))
    }
    if (is.na(cut_at)) {
        p_comp_n <- counts_plot(c(0, max(comp_df$n) * 1.05)) + labs(title = "Cell Count by Type")
    } else {
        break_line <- function(at) geom_hline(yintercept = at, linetype = "22", linewidth = 0.5)
        upper <- counts_plot(c(cut_at, max(comp_df$n) * 1.05)) + break_line(cut_at) +
            labs(title = sprintf("Cell Count by Type (y axis broken at %s)",
                                 format(round(cut_at), big.mark = ",")), x = NULL) +
            theme(legend.position = "none", axis.text.x = element_blank(),
                  axis.ticks.x = element_blank(), axis.line.x = element_blank())
        lower <- counts_plot(c(0, cut_at)) + break_line(cut_at)
        p_comp_n <- wrap_plots(upper, lower, ncol = 1, heights = c(1, 2.2))
    }

    celltype_page <- wrap_plots(p_comp_pct, p_comp_n, ncol = 1) +
        plot_annotation(
            title    = "Cell Type Annotations",
            subtitle = paste0("XGBoost rank-gene classifier predictions",
                              if (nchar(cv_label) > 0) paste0("\n", cv_label) else ""),
            theme    = page_theme
        )

    pdf(celltype_page_pdf, width = 8.5, height = 11)
        print(celltype_page)
    dev.off()
    cat(sprintf("[INFO] Cell type page saved: %s\n", celltype_page_pdf))
}


# ── Page 5: Segger metrics (auto-discovered) ────────────────────────────────────

all_mecr      <- list()
all_contam    <- list()   # source x target matrix per method
all_sens      <- list()
all_mecr_area <- list()
for (method in as.character(method_levels)) {
    all_mecr[[method]]      <- read_family("segger_mecr", method)
    all_sens[[method]]      <- read_family("segger_sensitivity", method)
    all_mecr_area[[method]] <- read_family("segger_mecr_area", method)
    contam <- read_family("segger_contamination", method)
    if (!is.null(contam)) {
        all_contam[[method]] <- tapply(contam$contamination,
                                       list(contam$source_cell_type, contam$target_cell_type),
                                       function(v) v[1])
    }
}

has_segger <- length(all_contam) > 0 || length(all_mecr) > 0 ||
              length(all_sens) > 0   || length(all_mecr_area) > 0

if (has_segger) {
    segger_page_pdf <- sub("\\.pdf$", "_segger.pdf", celltype_page_pdf)
    pdf(segger_page_pdf, width = 8.5, height = 11)
    contam_long <- bind_rows(lapply(names(all_contam), function(method) {
        df <- as.data.frame(as.table(all_contam[[method]]))
        colnames(df) <- c("source", "target", "contamination")
        df$method <- method
        df[is.finite(df$contamination), ]
    }))

    # ── Contamination heatmaps: every method on one page, shared axes and scale ──
    if (length(all_contam) > 0) {
        contam_long$method <- factor(contam_long$method, levels = method_levels)
        # a few extreme pairs would wash out everything else: cap the colour scale
        cap <- quantile(contam_long$contamination, 0.99, na.rm = TRUE)
        if (cap <= 0) cap <- max(contam_long$contamination)
        p_heat <- ggplot(contam_long, aes(x = target, y = source,
                                          fill = pmin(contamination, cap))) +
            geom_tile() +
            facet_wrap(~method, ncol = 4) +
            scale_fill_gradient(low = "grey96", high = "#9B2226", name = "Contamination") +
            coord_fixed() +
            labs(x = "Target cell type", y = "Source cell type") +
            theme_minimal(base_size = 8, base_family = font) +
            theme(axis.text.x  = element_text(angle = 90, hjust = 1, vjust = 0.5, size = 4),
                  axis.text.y  = element_text(size = 4),
                  panel.grid   = element_blank(),
                  panel.border = element_rect(colour = "black", fill = NA, linewidth = 0.8),
                  panel.spacing = unit(0.25, "cm"),
                  strip.text   = element_text(size = 8, face = "bold"),
                  legend.position = "bottom") +
            plot_annotation(
                title    = "Contamination Heatmaps",
                subtitle = sprintf("Colour scale capped at the 99th percentile (%.2f); higher values share the darkest colour", cap),
                theme    = page_theme)
        print(p_heat)
    }

    # ── Quality metrics and MECR vs area: one page, one method key ──
    plain <- base_theme +
        theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5),
              panel.grid.major.x = element_blank())
    method_box <- function(df, column, title, ylab) {
        df$method <- factor(df$method, levels = method_levels)
        top <- quantile(df[[column]], 0.75, na.rm = TRUE) + 1.5 * IQR(df[[column]], na.rm = TRUE)
        ggplot(df, aes(x = method, y = .data[[column]], fill = method)) +
            bands() + boxes_layer() +
            coord_cartesian(ylim = c(0, top * 1.05)) +
            fill_scale + labs(title = title, x = "Method", y = ylab) + plain
    }
    boxes <- list()
    if (length(all_contam) > 0) boxes$contam <- method_box(contam_long, "contamination", "Contamination", "Contamination score")
    if (length(all_mecr) > 0)   boxes$mecr   <- method_box(bind_rows(all_mecr), "mecr", "MECR", "Co-expression rate")
    if (length(all_sens) > 0)   boxes$sens   <- method_box(bind_rows(all_sens), "sensitivity", "Sensitivity", "Marker sensitivity")
    rows <- list()
    if (length(boxes) > 0) rows$boxes <- wrap_plots(boxes, nrow = 1)

    if (length(all_mecr_area) > 0) {
        area_df <- bind_rows(all_mecr_area)
        area_df$method <- factor(area_df$method, levels = method_levels)
        rows$area <- ggplot(area_df, aes(x = average_area, y = average_mecr,
                                         color = method, fill = method)) +
            geom_ribbon(show.legend = TRUE, aes(ymin = average_mecr - sqrt(variance_mecr / num_cells),
                            ymax = average_mecr + sqrt(variance_mecr / num_cells)),
                        alpha = 0.15, color = NA) +
            geom_line(linewidth = 1.2) +
            geom_point(size = 2.2) +
            color_scale + fill_scale +
            coord_cartesian(ylim = c(0, NA)) +
            labs(title = "MECR vs Cell Area (band: 1 standard error)",
                 x = expression(Average ~ cell ~ area ~ (mu * m^2)), y = "Average MECR") +
            base_theme
    }

    if (length(rows) > 0) {
        metrics_page <- wrap_plots(rows, ncol = 1) +
            plot_layout(guides = "collect") +
            plot_annotation(
                title    = "Segger Segmentation Quality Metrics",
                subtitle = "Computed from reference-derived marker genes",
                theme    = page_theme) &
            guides(fill = guide_legend(nrow = 2), color = guide_legend(nrow = 2)) &
            key_theme
        print(metrics_page)
    }

    dev.off()
    cat(sprintf("[INFO] Segger page saved: %s\n", segger_page_pdf))
}
