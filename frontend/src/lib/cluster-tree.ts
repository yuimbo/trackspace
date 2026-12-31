// ─── Visible cluster tree ────────────────────────────────────
//
// Shared view model for the sidebar cluster panel and the selected-tracks
// overlay's Clusters tab: cut at the active granularity, skip lopsided
// intermediate levels, flatten pass-through/repeated nesting, and keep visible
// sibling labels unique.

import type { ClusterTreeNode, Model } from "../model";

const CLUSTER_TREE_MIN_SPLIT_RATIO = 0.1;
const CLUSTER_RES_EPS = 1e-6;

function flattenRepetitiveClusterTree(
  nodes: ClusterTreeNode[],
): ClusterTreeNode[] {
  const out: ClusterTreeNode[] = [];
  for (const node of nodes) {
    let children = flattenRepetitiveClusterTree(node.children);
    if (children.length === 1) {
      out.push(...children);
      continue;
    }
    const key = node.name.trim().toLowerCase();
    let changed = true;
    while (changed && children.length > 1) {
      changed = false;
      const next: ClusterTreeNode[] = [];
      for (const child of children) {
        const duplicate =
          child.name.trim().toLowerCase() === key &&
          child.children.length > 0;
        const hasBranchSibling = children.some(
          (other) => other !== child && other.children.length > 0,
        );
        if (duplicate && !hasBranchSibling) {
          next.push(...child.children);
          changed = true;
        } else {
          next.push(child);
        }
      }
      children = next;
    }
    if (children.length === 1) {
      out.push(...children);
      continue;
    }
    out.push({ ...node, children });
  }
  return out;
}

function disambiguateSiblingLabels(
  nodes: ClusterTreeNode[],
): ClusterTreeNode[] {
  const withChildren = nodes.map((node) => ({
    ...node,
    children: disambiguateSiblingLabels(node.children),
  }));
  const counts = new Map<string, number>();
  for (const node of withChildren) {
    const key = (node.display_name || node.name).trim().toLowerCase();
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return withChildren.map((node) => {
    const base = node.display_name || node.name;
    if ((counts.get(base.trim().toLowerCase()) ?? 0) > 1) {
      return { ...node, display_name: `${base} · ${node.resolution}` };
    }
    return node;
  });
}

function trimVisibleClusterTree(
  nodes: ClusterTreeNode[],
  view: { activeResolution: number; skip: Set<number> },
): ClusterTreeNode[] {
  const out: ClusterTreeNode[] = [];
  for (const node of nodes) {
    if (node.resolution > view.activeResolution + CLUSTER_RES_EPS) continue;
    if (view.skip.has(node.resolution)) {
      out.push(...trimVisibleClusterTree(node.children, view));
      continue;
    }
    out.push({
      ...node,
      children: trimVisibleClusterTree(node.children, view),
    });
  }
  return out;
}

/** The rendered cluster hierarchy for the model's active granularity. */
export function visibleClusterTree(
  m: Pick<Model, "clusterTree" | "clusterResolutions" | "clusterResolution">,
): ClusterTreeNode[] {
  if (!m.clusterTree.length) return [];
  const resolutions = [...m.clusterResolutions].sort((a, b) => a - b);
  let activeResolution = m.clusterResolution;
  if (resolutions.length && !resolutions.includes(activeResolution)) {
    activeResolution = resolutions.reduce((best, res) =>
      Math.abs(res - activeResolution) < Math.abs(best - activeResolution)
        ? res
        : best,
    );
  }
  const scores = new Map<number, number>();
  const walk = (nodes: ClusterTreeNode[]): void => {
    for (const node of nodes) {
      if (!node.children.length) continue;
      const childRes = node.children[0].resolution;
      const overlaps = node.children.map((c) => c.overlap);
      const total = overlaps.reduce((a, b) => a + b, 0);
      const max = Math.max(...overlaps);
      const ratio = node.size > 0 ? Math.max(0, total - max) / node.size : 0;
      scores.set(childRes, Math.max(scores.get(childRes) ?? 0, ratio));
      walk(node.children);
    }
  };
  walk(m.clusterTree);
  const coarsest = resolutions.length
    ? resolutions[0]
    : Math.min(...m.clusterTree.map((n) => n.resolution));
  const skip = new Set<number>();
  for (const [res, score] of scores) {
    if (
      res < activeResolution - CLUSTER_RES_EPS &&
      res > coarsest + CLUSTER_RES_EPS &&
      score < CLUSTER_TREE_MIN_SPLIT_RATIO
    ) {
      skip.add(res);
    }
  }
  const trimmed = trimVisibleClusterTree(m.clusterTree, {
    activeResolution,
    skip,
  });
  return disambiguateSiblingLabels(flattenRepetitiveClusterTree(trimmed));
}
