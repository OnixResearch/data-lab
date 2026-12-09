# Theta-3B Weight-Space Delta Lineage & Multi-Gen Placebo Screening DAG (Lattice Nickel)
#
# Multi-stage workflow orchestrated natively in Lattice (`*.ncl`):
#   [0: audit-multigen-lineage]    (data-lab: G1/G2 + theta_delta_refined / theta_delta_latent_midpoint / placebo_shuffled_latent)
#   [1: audit-theta-delta-lineage] (data-lab: fail-closed weight-space delta fidelity, latent midpoint & placebo screen)
#   [2: merge-all]                 (native Merge(all) fan-in barrier)
#   [3: seal-summary]              (emits completion summary with manifest digests)

let shell_node = fun node_id node_label first_port col row =>
  {
    id = node_id,
    label = node_label,
    x = col * 28,
    y = row * 8,
    input_ports = [ { id = first_port, label = "stdin", type_tag = "string" } ],
    output_ports = [
      { id = first_port + 1, label = "stdout", type_tag = "string" },
      { id = first_port + 2, label = "stderr", type_tag = "string" },
      { id = first_port + 3, label = "exit", type_tag = "exitcode" },
    ],
  }
in
let merge_node = fun node_id node_label first_port inputs col row =>
  let n = std.array.length inputs in
  {
    id = node_id,
    label = node_label,
    x = col * 28,
    y = row * 8,
    input_ports =
      std.array.map_with_index
        (fun i lbl => { id = first_port + i, label = lbl, type_tag = "any" })
        inputs,
    output_ports = [ { id = first_port + n, label = "merged", type_tag = "any" } ],
  }
in
let shell_cfg = fun nid timeout cmd =>
  {
    node_id = nid,
    kind = "shell",
    command = cmd,
    cwd = [],
    env = [],
    timeout_secs = timeout,
    pipe_stdin = true,
  }
in
{
  meta = {
    name = "theta-delta-lineage",
    description = "Verify multi-generation lineage with Theta-3B delta/placebo control arms and weight-space delta fidelity/solo-retention screening via data-lab",
    created = "2026-12-09T18:40:00Z",
    modified = "2026-12-09T18:40:00Z",
  },
  nodes = [
    shell_node 0 "audit-multigen-lineage" 0 0 0,
    shell_node 1 "audit-theta-delta-lineage" 4 0 1,
    merge_node 2 "merge-all" 8 ["multigen", "theta_delta"] 1 0,
    shell_node 3 "seal-summary" 11 2 0,
  ],
  edges = [
    { source = 1, target = 8 },
    { source = 5, target = 9 },
    { source = 10, target = 11 },
  ],
  configs = [
    shell_cfg 0 120 "set -eu; OUT=\"$DATALAB_RUN_ROOT/multigen-lineage\"; if [ -n \"${MULTIGEN_INPUT_JSON:-}\" ]; then \"$DATALAB_BIN\" audit-multigen-lineage --input \"$MULTIGEN_INPUT_JSON\" --out \"$OUT\" >/dev/null; else \"$DATALAB_BIN\" audit-multigen-lineage --out \"$OUT\" >/dev/null; fi; test -f \"$OUT/COMPLETE\"; printf '%s' \"$OUT\"",
    shell_cfg 1 120 "set -eu; OUT=\"$DATALAB_RUN_ROOT/theta-delta-lineage\"; if [ -n \"${THETA_DELTA_INPUT_JSON:-}\" ]; then \"$DATALAB_BIN\" audit-theta-delta-lineage --input \"$THETA_DELTA_INPUT_JSON\" --out \"$OUT\" >/dev/null; else \"$DATALAB_BIN\" audit-theta-delta-lineage --out \"$OUT\" >/dev/null; fi; test -f \"$OUT/COMPLETE\"; printf '%s' \"$OUT\"",
    {
      node_id = 2,
      kind = "merge",
      command = "",
      cwd = [],
      env = [],
      timeout_secs = 60,
      pipe_stdin = true,
      merge_policy = "all",
      merge_required_inputs = ["multigen", "theta_delta"],
    },
    shell_cfg 3 60 "set -eu; printf 'theta-delta-lineage: COMPLETE (%s)' \"$DATALAB_RUN_ROOT\"",
  ],
}
