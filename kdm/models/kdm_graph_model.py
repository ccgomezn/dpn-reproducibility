import keras
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import pairwise_distances

# Assuming these utility functions and layers are defined elsewhere in your project
from ..layers import KDMLayer, RBFKernelLayer, CosineKernelLayer
from ..utils import pure2dm, dm2discrete, cartesian_product

class KDMGraphModel(keras.Model):
    def __init__(self,
                 encoded_size,
                 dim_y,
                 encoder,
                 n_comp,
                 sigma=0.1,
                 nodes=[],
                 edges=[],
                 merge_mode='cartesian',
                 **kwargs):
        super().__init__(**kwargs)
        self.dim_y = dim_y
        self.n_comp = n_comp
        self.merge_mode = merge_mode
        self.graph = nx.DiGraph()

        # Adding nodes and edges to the graph
        self.graph.add_nodes_from([node['name'] for node in nodes])
        self.graph.add_edges_from(edges)

        # Creating the layer dictionary
        self.layers_dict = {}
        for node in nodes:
            if 'type' in node and node['type'] == 'input':
                self.layers_dict[node['name']] = keras.layers.Input(shape=(1,), dtype='float32')
            else:
                kernel = node.get('kernel', RBFKernelLayer(sigma=sigma, dim=encoded_size, trainable=True))
                dim_x = node.get('dim_x', encoded_size)
                dim_y = node.get('dim_y', dim_y)
                n_comp = node.get('n_comp', n_comp)
                # Extract regularization parameters
                l1_x = node.get('l1_x', 0.)
                l1_y = node.get('l1_y', 0.)
                l1_act = node.get('l1_act', 0.)
                generative = node.get('generative', 0.)
                # Extract trainability flags
                w_train = node.get('w_train', True)
                x_train = node.get('x_train', True)
                y_train_flag = node.get('y_train', True)
                self.layers_dict[node['name']] = KDMLayer(
                    kernel=kernel,
                    dim_x=dim_x,
                    dim_y=dim_y,
                    n_comp=n_comp,
                    l1_x=l1_x,
                    l1_y=l1_y,
                    l1_act=l1_act,
                    generative=generative,
                    w_train=w_train,
                    x_train=x_train,
                    y_train=y_train_flag,
                )

    def call(self, inputs):
        node_outputs = {node: None for node in self.graph.nodes}

        # Setting the inputs to the graph
        for node, value in inputs.items():
            node_outputs[node] = value

        # Processing nodes in topological order
        for node in nx.topological_sort(self.graph):
            if node_outputs[node] is not None:
                continue
            # Get the inputs to this node
            input_nodes = list(self.graph.predecessors(node))
            if len(input_nodes) > 1:
                input_data = [node_outputs[in_node] for in_node in input_nodes]
                if self.merge_mode == 'concat':
                    merged_prbs = keras.ops.concatenate(input_data, axis=-1)
                else:
                    merged_prbs = cartesian_product(input_data)
                rho_x = pure2dm(merged_prbs)
            else:
                rho_x = node_outputs[input_nodes[0]]
                rho_x = pure2dm(rho_x)

            # Compute the output for this node
            rho_y = self.layers_dict[node](rho_x)
            node_outputs[node] = dm2discrete(rho_y)

        # Return the output of the final node
        final_node = list(self.graph.nodes)[-1]

        return node_outputs[final_node]

    def init_components(self, samples_x, samples_y, init_sigma=False, sigma_mult=1, node_name=None):
        samples_x = samples_x.astype(np.float32)
        samples_y = samples_y.astype(np.float32)
        
        # For sigma calculation, use numpy array directly
        if init_sigma:
            distances = pairwise_distances(samples_x)
            sigma = np.mean(distances) * sigma_mult
            self.layers_dict[node_name].kernel.sigma.assign(sigma)
        
        # Convert to tensor for assignment to model variables
        encoded_x = keras.layers.Identity()(samples_x)
        self.layers_dict[node_name].c_x.assign(encoded_x)
        self.layers_dict[node_name].c_y.assign(samples_y)
        self.layers_dict[node_name].c_w.assign(
            keras.ops.ones((self.layers_dict[node_name].n_comp,)) / self.layers_dict[node_name].n_comp)

    def cache_forward(self, inputs):
        """Run the forward pass and return each node's dm2discrete output.

        Mirrors `call` exactly but returns the full per-node state dict instead
        of only the final node. Returns numpy arrays keyed by node name.

        This is a general-purpose forward-state accessor: for any input it exposes
        the propagated per-node discrete outputs, including the target node's label
        posterior p(y | x_observed). Note that it is NOT used to condition
        `query_discrete_feature` on the label: the target label posterior is a
        single scalar per row and cancels under that query's per-row responsibility
        normalization, so it cannot alter the per-component discrete conditional
        p(x_f | x_{d\\f}) (see query_discrete_feature for the full argument).
        """
        import numpy as _np
        from ..utils import pure2dm, dm2discrete, cartesian_product

        node_outputs = {node: None for node in self.graph.nodes}
        for node, value in inputs.items():
            node_outputs[node] = keras.ops.convert_to_tensor(
                _np.asarray(value, dtype=_np.float32))
        for node in nx.topological_sort(self.graph):
            if node_outputs[node] is not None:
                continue
            input_nodes = list(self.graph.predecessors(node))
            if len(input_nodes) > 1:
                data = [node_outputs[n] for n in input_nodes]
                merged = (keras.ops.concatenate(data, axis=-1)
                          if self.merge_mode == 'concat'
                          else cartesian_product(data))
                rho_x = pure2dm(merged)
            else:
                rho_x = pure2dm(node_outputs[input_nodes[0]])
            node_outputs[node] = dm2discrete(self.layers_dict[node](rho_x))
        return {n: keras.ops.convert_to_numpy(v)
                for n, v in node_outputs.items() if v is not None}

    def query_discrete_feature(self, observed_inputs, block_start, block_width,
                               use_label=None):
        """Reverse query p(x_f | x_{d\\f}) for a held-out discrete feature.

        Answers the categorical conditional of one held-out discrete FEATURE given
        the *other* observed discrete features, through the ``discrete_processed``
        Cosine branch. The held-out one-hot block
        ``[block_start, block_start+block_width)`` must be zeroed in
        ``observed_inputs['discrete_input']``. Returns a normalized categorical over
        that block. See the Task 43 derivation.

        Semantics: this is p(x_f | x_{d\\f}) — conditioning on the *other discrete
        features only*. It is NOT conditioned on the label y.

        ``use_label`` (DOCUMENTED NO-OP): kept for API stability. Label conditioning
        is intentionally NOT applied here because there is no principled per-component
        label factor recoverable through this branch:

          * The discrete-branch KDMLayer's ``c_y`` is a PCA projection of one-hot
            rows (``dim_y_disc``); its axes have no correspondence to the label
            classes {0..K-1}, so squaring an arbitrary PCA coordinate would reweight
            responsibilities by a meaningless axis (and would fire silently whenever
            ``dim_y_disc >= n_classes``). We do NOT do that.
          * The genuine class amplitudes live on the TARGET layer's ``c_y``
            (init'd as ``np.eye(2)[y]``), but the target layer indexes the *merged*
            cartesian-product of the continuous and discrete branches, so its
            components do not map 1:1 to the discrete-branch components whose
            responsibilities we reweight. The only per-row signal ``cache_forward``
            can expose is the label posterior p(y | x_observed), which — being a
            single scalar per row — cancels under the per-row responsibility
            normalization below and therefore cannot change this conditional.

        Consequently, per the Task 43 review, ``use_label`` is a no-op and the
        query/metric is reported as p(x_f | x_{d\\f}) rather than "... | y".
        ``self._last_label_conditioned`` is always ``False``.

        Unlike the RBF (continuous) branch, the Cosine branch is NOT a Gaussian:
        no sigma / sqrt(2) variance convention applies here. Responsibilities are
        built from cosine similarities squared (matching KDMLayer.call's
        square(out_vw)) and the held-out categorical is read directly off the
        L2-normalized (non-negative) prototypes.

        Edge cases (the returned rows always sum to 1):
          * ``block_width <= 0`` raises ``ValueError`` (no categorical to read).
          * A row whose masked observation is all-zeros (zero-norm) or whose
            responsibilities collapse to ~0 falls back to a UNIFORM categorical
            ``1/block_width`` over the block, so probabilities still sum to 1.
        """
        import numpy as _np
        if block_width is None or block_width <= 0:
            raise ValueError(
                f"block_width must be a positive integer, got {block_width!r}")

        layer = self.layers_dict['discrete_processed']
        c_x = keras.ops.convert_to_numpy(layer.c_x)            # (n_comp, disc_dim)
        c_w = keras.ops.convert_to_numpy(layer.c_w)            # (n_comp,)
        x_obs = _np.asarray(observed_inputs['discrete_input'], dtype=_np.float32)
        bs = x_obs.shape[0]

        # Mixture weights, matching KDMLayer.call.
        eps = 1e-6
        w = _np.abs(c_w) + eps
        w = w / w.sum()                                        # (n_comp,)

        # L2-normalize prototypes (Cosine kernel normalizes both args internally).
        proto = c_x / (_np.linalg.norm(c_x, axis=1, keepdims=True) + eps)  # (n_comp, disc_dim)

        # Observation with the held-out block masked out.
        obs = x_obs.copy()
        obs[:, block_start:block_start + block_width] = 0.0
        obs_norm = _np.linalg.norm(obs, axis=1, keepdims=True)             # (bs, 1)
        obs_n = obs / (obs_norm + eps)                                     # (bs, disc_dim)

        # Responsibilities: w_j * cos(obs, proto_j)^2, normalized per row.
        sim = obs_n @ proto.T                                  # (bs, n_comp)
        resp = w[_np.newaxis, :] * (sim ** 2)                  # (bs, n_comp)

        # Label conditioning is a DOCUMENTED NO-OP (see docstring). We never reweight
        # by the discrete branch's PCA c_y, and the target-layer class amplitudes do
        # not map 1:1 to these components; the only graph-derivable label signal
        # (p(y|x_obs) per row) cancels under per-row normalization. Kept for API
        # stability; flag is always False.
        self._last_label_conditioned = False

        resp_sum = resp.sum(axis=1, keepdims=True)             # (bs, 1)
        resp = resp / (resp_sum + eps)                         # (bs, n_comp)

        # Read off the held-out block from the (non-negative) normalized prototypes.
        block = _np.clip(proto[:, block_start:block_start + block_width], 0.0, None)  # (n_comp, width)
        probs = resp @ block                                   # (bs, width)

        # Edge-case safety: rows with a zero-norm masked observation, collapsed
        # responsibilities, or an all-zero block readout have no evidence -> fall
        # back to a uniform categorical so every row still sums to 1.
        probs_sum = probs.sum(axis=1, keepdims=True)           # (bs, width) -> (bs, 1)
        degenerate = (
            (obs_norm.reshape(bs) <= eps)
            | (resp_sum.reshape(bs) <= eps)
            | (probs_sum.reshape(bs) <= eps)
        )                                                      # (bs,)
        if _np.any(degenerate):
            probs[degenerate] = 1.0 / block_width
            probs_sum = probs.sum(axis=1, keepdims=True)
        probs = probs / (probs_sum + eps)
        return {'probs': probs, 'pred': probs.argmax(axis=1)}

    def _resolve_query_layer(self, target_kind, layer_name, observed_inputs=None):
        """Pick the KDMLayer the reverse query operates on.

        Resolution order:
        1. An explicit ``layer_name`` always wins.
        2. Otherwise the operating layer is the one the caller supplied an
           observed ``'<layer>_input_state'`` for, since that is the layer
           being conditioned on. (A discrete/label query then reads the class
           amplitudes off that same layer's ``c_y``.)
        3. If no state key is present, fall back to the target-kind default:
           continuous queries operate on the ``'continuous_processed'`` branch
           (whose ``c_x`` lives in standardized feature space); discrete/label
           queries operate on the final/target node's output axis.
        """
        if layer_name is not None:
            return layer_name
        if observed_inputs is not None:
            present = [name for name in self.layers_dict
                       if f'{name}_input_state' in observed_inputs]
            if present:
                # Prefer 'continuous_processed' when supplied (its c_x is in
                # feature space); otherwise the first layer with a state key.
                if 'continuous_processed' in present:
                    return 'continuous_processed'
                return present[0]
        if target_kind == 'continuous':
            if 'continuous_processed' in self.layers_dict:
                return 'continuous_processed'
            return list(self.graph.nodes)[-1]
        return list(self.graph.nodes)[-1]

    def _rbf_conditional(self, layer, x_obs, obs_mask, target_dim,
                         label=None, label_class=None, grid=None, n_grid=200):
        """Reverse conditional p(x_target_dim | x_obs[, y]) for one RBF KDM layer.

        Implements the paper's reverse-conditional equation directly on the
        layer's component mixture, RETAINING the RBF normalizer via
        kernel.log_weight() so the density in x is valid.

        SQUARED-KERNEL VARIANCE CONVENTION (variance sigma^2 / 2).
        Every density-bearing path in the KDM codebase SQUARES the RBF kernel:
        RBFKernelLayer.call returns k = exp(-||.||^2 / (2 sigma^2)), and
        KDMLayer.call weights each component by keras.ops.square(k) =
        exp(-||.||^2 / sigma^2). Squaring HALVES the effective variance, so a
        component's Gaussian in x has variance sigma^2 / 2, i.e. effective
        standard deviation sigma_eff = sigma / sqrt(2). This is the canonical
        statement of what a KDM RBF layer represents, made explicit by the
        framework's own reference Gaussian mixture KDMDenEstModel.get_distrib,
        which uses scale = self.kernel.sigma / np.sqrt(2.). The RBFKernelLayer
        log_weight() = -dim*log(sigma) - dim*log(4 pi) is likewise exactly the
        normalizer for exp(-||.||^2 / sigma^2) (variance sigma^2 / 2), NOT for
        exp(-||.||^2 / (2 sigma^2)) (variance sigma^2). The layer therefore
        encodes

            p(x, c) ~ sum_j w_j * N(x; c_x[j], sigma_eff^2 I) * (yhat[j, c])^2,
            sigma_eff = sigma / sqrt(2),

        with w_j = normalized(|c_w|+eps), yhat[j] = c_y[j]/||c_y[j]||, and
        per-Gaussian log-normalizer 0.5 * kernel.log_weight()
        = -0.5*dim*log(sigma) - 0.5*dim*log(4 pi). Diagonal covariance makes each
        coordinate conditionally independent given the component, so conditioning
        on the observed coordinates only reweights the components (responsibilities
        r_j) and the conditional over the held-out coordinate is the 1-D Gaussian
        mixture sum_j r_j * N(x_t; c_x[j, target_dim], sigma_eff^2). Using
        sigma_eff throughout makes the query's per-component responsibilities
        MATCH the forward KDMLayer.call component weighting on the same input
        (see examples/tests/test_reverse_query_shapes.py).

        Args:
            layer: a KDMLayer whose kernel is an RBFKernelLayer.
            x_obs: (bs, dim_x) array; only columns where obs_mask is True are used.
            obs_mask: (dim_x,) bool array of observed coordinates.
            target_dim: int index of the held-out coordinate to predict.
            label: optional (bs,) int array of the conditioning label class per row.
            label_class: optional int; if set, condition all rows on this class.
            grid: optional (n_grid,) evaluation grid; if None, built per batch below.
            n_grid: grid resolution when grid is None.

        Returns:
            dict(mean (bs,), var (bs,), grid (n_grid,), density (bs, n_grid),
                 responsibilities (bs, n_comp)).
        """
        import keras
        c_x = keras.ops.convert_to_numpy(layer.c_x).astype(np.float64)   # (n_comp, dim_x)
        c_y = keras.ops.convert_to_numpy(layer.c_y).astype(np.float64)   # (n_comp, dim_y)
        c_w = keras.ops.convert_to_numpy(layer.c_w).astype(np.float64)   # (n_comp,)
        sigma = float(keras.ops.convert_to_numpy(layer.kernel.sigma))
        sigma = max(sigma, float(layer.kernel.min_sigma))
        # Squared-kernel convention: the density-bearing component Gaussian has
        # variance sigma^2 / 2 (see docstring; cf. KDMDenEstModel.get_distrib
        # scale = sigma / sqrt(2)). Use sigma_eff = sigma / sqrt(2) throughout so
        # the query's responsibilities match the forward KDMLayer.call weighting.
        sigma_eff = sigma / np.sqrt(2.0)

        n_comp = c_x.shape[0]
        w = np.abs(c_w) + 1e-12
        w = w / w.sum()                                                  # (n_comp,)
        # L2-normalize the OUTPUT amplitudes only (independent of dim_x).
        y_norm = c_y / (np.linalg.norm(c_y, axis=1, keepdims=True) + 1e-12)  # (n_comp, dim_y)

        x_obs = np.asarray(x_obs, dtype=np.float64)                      # (bs, dim_x)
        bs = x_obs.shape[0]
        obs_idx = np.where(obs_mask)[0]

        # Log Gaussian on observed coords (retained normalizer, half of log_weight per Gaussian).
        # Variance is sigma_eff^2 = sigma^2/2 (squared-kernel convention), so the
        # exponent is -||.||^2/(2 sigma_eff^2) = -||.||^2/sigma^2, matching the
        # squared RBF used by KDMLayer.call. The retained per-Gaussian normalizer
        # 0.5*log_weight() = -0.5*d_obs*log(sigma) - 0.5*d_obs*log(4 pi) is a
        # per-component constant that cancels in the responsibility softmax.
        d_obs = len(obs_idx)
        log_norm = -0.5 * d_obs * np.log(sigma) - 0.5 * d_obs * np.log(4.0 * np.pi)
        diff = x_obs[:, None, obs_idx] - c_x[None, :, obs_idx]           # (bs, n_comp, d_obs)
        sq = np.sum(diff ** 2, axis=2)                                   # (bs, n_comp)
        log_gauss = -sq / (2.0 * sigma_eff ** 2) + log_norm             # (bs, n_comp)

        # Label factor (yhat[j, c])^2 if conditioning on a label.
        log_lab = np.zeros((bs, n_comp))
        if label_class is not None:
            log_lab = np.log(np.clip(y_norm[:, int(label_class)] ** 2, 1e-12, None))[None, :]
            log_lab = np.broadcast_to(log_lab, (bs, n_comp))
        elif label is not None:
            label = np.asarray(label).astype(int)
            sq_y = np.clip(y_norm ** 2, 1e-12, None)                    # (n_comp, dim_y)
            # Select (yhat[j, label_b])^2 per row b and component j -> (bs, n_comp).
            log_lab = np.log(sq_y[np.arange(n_comp)[None, :], label[:, None]])

        # Responsibilities.
        log_r = np.log(w)[None, :] + log_gauss + log_lab                # (bs, n_comp)
        log_r -= log_r.max(axis=1, keepdims=True)
        r = np.exp(log_r)
        r = r / r.sum(axis=1, keepdims=True)                            # (bs, n_comp)

        mu_t = c_x[:, target_dim]                                       # (n_comp,)
        mean = r @ mu_t                                                 # (bs,)
        # Within-component variance is sigma_eff^2 = sigma^2/2 (squared-kernel).
        second = r @ (mu_t ** 2 + sigma_eff ** 2)                      # E[x^2]
        var = np.clip(second - mean ** 2, 1e-8, None)                  # (bs,)

        if grid is None:
            lo = float(mu_t.min() - 4 * sigma_eff)
            hi = float(mu_t.max() + 4 * sigma_eff)
            grid = np.linspace(lo, hi, n_grid)
        else:
            grid = np.asarray(grid, dtype=np.float64)
            n_grid = len(grid)
        # Mixture density on the grid: sum_j r_j N(g; mu_t[j], sigma_eff^2).
        gd = grid[None, None, :] - mu_t[None, :, None]                 # (1, n_comp, n_grid)
        comp_pdf = (np.exp(-gd ** 2 / (2.0 * sigma_eff ** 2))
                    / (sigma_eff * np.sqrt(2.0 * np.pi)))              # (1, n_comp, n_grid)
        density = np.einsum('bj,ejg->bg', r, comp_pdf)                 # (bs, n_grid)
        return {'mean': mean, 'var': var, 'grid': grid,
                'density': density, 'responsibilities': r}

    def query(self, observed_inputs, target_var, target_grid=None,
              target_kind='continuous', target_dim=0, n_grid=200,
              layer_name=None):
        """Reverse ('any-direction') query p(x_missing | x_observed[, y]).

        NON-FORWARD inference: instead of propagating features -> label, this
        conditions the operating layer's joint on an observed input state and
        reads out a distribution over a held-out input coordinate (continuous)
        or over the label (discrete). Continuous queries operate on the
        'continuous_processed' layer (whose c_x lives in standardized feature
        space); discrete queries operate on the final/target node. See
        _rbf_conditional for the exact tensor algebra (RBF Gaussian-mixture
        conditional with the retained log_weight() normalizer). Numerically
        validated in examples/tests/test_reverse_inference_synthetic.py before
        any dataset run.

        Args:
            observed_inputs: dict. Must contain '<layer>_input_state'
                (bs, dim_x_layer) for the operating layer resolved by
                _resolve_query_layer; it may contain 'label' (bs,) ints to
                condition a continuous query on the class.
            target_var: str name of the queried variable (bookkeeping only).
            target_grid: optional (n_grid,) grid for the continuous density.
            target_kind: 'continuous' or 'discrete'.
            target_dim: int coordinate index of the held-out continuous variable.
            n_grid: grid resolution for continuous densities.
            layer_name: optional explicit operating-layer name (overrides
                the target_kind-based resolution).

        Returns:
            continuous: dict(mean, var, grid, density, responsibilities).
            discrete:   dict(probs (bs, K), pred (bs,)).
        """
        import keras
        op_name = self._resolve_query_layer(target_kind, layer_name, observed_inputs)
        op_layer = self.layers_dict[op_name]
        state_key = f'{op_name}_input_state'
        if state_key not in observed_inputs:
            raise KeyError(
                f"query expected observed_inputs['{state_key}'] for layer '{op_name}'")
        x_state = np.asarray(observed_inputs[state_key], dtype=np.float64)
        dim_x = x_state.shape[1]

        if target_kind == 'discrete':
            # p(y | x): forward mixture over the target layer's output axis.
            c_y = keras.ops.convert_to_numpy(op_layer.c_y).astype(np.float64)
            y_norm = c_y / (np.linalg.norm(c_y, axis=1, keepdims=True) + 1e-12)
            obs_mask = np.ones(dim_x, dtype=bool)
            base = self._rbf_conditional(
                op_layer, x_state, obs_mask, target_dim=0,
                label=None, label_class=None, n_grid=2)
            r = base['responsibilities']                                # (bs, n_comp)
            probs = r @ (y_norm ** 2)                                   # (bs, K)
            probs = probs / probs.sum(axis=1, keepdims=True)
            return {'probs': probs, 'pred': np.argmax(probs, axis=1)}

        # Continuous: hold out target_dim, observe the remaining coords (+ optional label).
        obs_mask = np.ones(dim_x, dtype=bool)
        obs_mask[target_dim] = False
        label = observed_inputs.get('label', None)
        return self._rbf_conditional(
            op_layer, x_state, obs_mask, target_dim=target_dim,
            label=label, label_class=None, grid=target_grid, n_grid=n_grid)
