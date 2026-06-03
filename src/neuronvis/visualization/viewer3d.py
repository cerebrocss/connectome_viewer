import os
from pathlib import Path

import numpy as np
from vispy import app, io, scene, visuals
from vispy.gloo import VertexBuffer
from vispy.visuals.filters import Filter
from vispy.visuals.shaders import Function

from neuronvis.core.swc_loader import AUTO_ATLAS_PATH, NeuronTree
from neuronvis.utils.atlas import BrainRegion


class BrainShellFilter(Filter):
    """
    Shell-like brain mesh filter.

    This recreates the upstream "center almost transparent, edge semi-transparent"
    look while staying inside the current SceneCanvas pipeline.
    """

    VERT_SHADER = """
    varying vec3 v_shell_normal_vec;
    varying vec3 v_shell_eye_vec;

    void prepare_brain_shell() {
        vec4 pos_scene = $render2scene(gl_Position);

        vec4 normal_scene = $visual2scene(vec4($normal, 1.0));
        vec4 origin_scene = $visual2scene(vec4(0.0, 0.0, 0.0, 1.0));
        normal_scene /= normal_scene.w;
        origin_scene /= origin_scene.w;
        v_shell_normal_vec = normalize(normal_scene.xyz - origin_scene.xyz);

        vec4 pos_doc = $scene2doc(pos_scene);
        pos_doc /= pos_doc.w;
        vec4 pos_front = pos_doc;
        vec4 pos_back = pos_doc;
        pos_front.z -= 1e-5;
        pos_back.z += 1e-5;
        pos_front = $doc2scene(pos_front);
        pos_back = $doc2scene(pos_back);
        v_shell_eye_vec = normalize(pos_back.xyz / pos_back.w - pos_front.xyz / pos_front.w);
    }
    """

    FRAG_SHADER = """
    varying vec3 v_shell_normal_vec;
    varying vec3 v_shell_eye_vec;

    void apply_brain_shell() {
        vec3 normal_vec = normalize(v_shell_normal_vec);
        vec3 eye_vec = normalize(v_shell_eye_vec);
        float raw_edginess = clamp(1.0 - abs(dot(normal_vec, eye_vec)), 0.0, 1.0);
        float edginess = pow(raw_edginess, $edge_gamma);
        float opacity = smoothstep($edge_start, $edge_end, edginess) * $max_alpha * $alpha_scale;
        float blackness = smoothstep($darkness_start, 1.0, edginess) * $darkness_strength;
        vec3 color_rgb = mix(gl_FragColor.rgb * $body_scale, vec3(0.0, 0.0, 0.0), clamp(blackness, 0.0, 1.0));
        gl_FragColor = vec4(color_rgb, opacity);
    }
    """

    def __init__(
        self,
        alpha_scale=1.0,
        edge_start=0.30,
        edge_end=0.80,
        edge_gamma=1.0,
        max_alpha=0.50,
        darkness_start=0.80,
        darkness_strength=1.0,
        body_scale=0.80,
    ):
        self._normals = VertexBuffer(np.zeros((0, 3), dtype=np.float32))
        self._normals_cache = None

        vfunc = Function(self.VERT_SHADER)
        ffunc = Function(self.FRAG_SHADER)
        vfunc["normal"] = self._normals

        super().__init__(vcode=vfunc, fcode=ffunc)

        self.alpha_scale = alpha_scale
        self.edge_start = edge_start
        self.edge_end = edge_end
        self.edge_gamma = edge_gamma
        self.max_alpha = max_alpha
        self.darkness_start = darkness_start
        self.darkness_strength = darkness_strength
        self.body_scale = body_scale

    @property
    def alpha_scale(self):
        return self._alpha_scale

    @alpha_scale.setter
    def alpha_scale(self, value):
        self._alpha_scale = float(value)
        self.fshader["alpha_scale"] = self._alpha_scale

    @property
    def edge_start(self):
        return self._edge_start

    @edge_start.setter
    def edge_start(self, value):
        self._edge_start = float(value)
        self.fshader["edge_start"] = self._edge_start

    @property
    def max_alpha(self):
        return self._max_alpha

    @max_alpha.setter
    def max_alpha(self, value):
        self._max_alpha = float(value)
        self.fshader["max_alpha"] = self._max_alpha

    @property
    def edge_end(self):
        return self._edge_end

    @edge_end.setter
    def edge_end(self, value):
        self._edge_end = float(value)
        self.fshader["edge_end"] = self._edge_end

    @property
    def edge_gamma(self):
        return self._edge_gamma

    @edge_gamma.setter
    def edge_gamma(self, value):
        self._edge_gamma = float(value)
        self.fshader["edge_gamma"] = self._edge_gamma

    @property
    def darkness_start(self):
        return self._darkness_start

    @darkness_start.setter
    def darkness_start(self, value):
        self._darkness_start = float(value)
        self.fshader["darkness_start"] = self._darkness_start

    @property
    def darkness_strength(self):
        return self._darkness_strength

    @darkness_strength.setter
    def darkness_strength(self, value):
        self._darkness_strength = float(value)
        self.fshader["darkness_strength"] = self._darkness_strength

    @property
    def body_scale(self):
        return self._body_scale

    @body_scale.setter
    def body_scale(self, value):
        self._body_scale = float(value)
        self.fshader["body_scale"] = self._body_scale

    def _update_data(self):
        if not self._attached or self._visual is None or self._visual.mesh_data is None:
            return

        normals = self._visual.mesh_data.get_vertex_normals(indexed="faces")
        if normals is None:
            normals = np.zeros((0, 3), dtype=np.float32)

        if normals is not self._normals_cache:
            self._normals_cache = normals
            self._normals.set_data(normals, convert=True)

    def on_mesh_data_updated(self, event):
        self._update_data()

    def _attach(self, visual):
        super()._attach(visual)

        self.vshader["render2scene"] = visual.transforms.get_transform("render", "scene")
        self.vshader["visual2scene"] = visual.transforms.get_transform("visual", "scene")
        self.vshader["scene2doc"] = visual.transforms.get_transform("scene", "document")
        self.vshader["doc2scene"] = visual.transforms.get_transform("document", "scene")

        visual.events.data_updated.connect(self.on_mesh_data_updated)
        self._update_data()

    def _detach(self, visual):
        visual.events.data_updated.disconnect(self.on_mesh_data_updated)
        super()._detach(visual)


class NeuronViewer:
    """Cross-platform neuron 3D viewer with shell-style brain rendering."""

    BRAIN_SHELL_PRESETS = {
        "soft": {
            "edge_start": 0.45,
            "edge_end": 0.92,
            "edge_gamma": 1.35,
            "max_alpha": 0.22,
            "darkness_start": 0.88,
            "darkness_strength": 0.55,
            "body_scale": 0.92,
        },
        "classic": {
            "edge_start": 0.30,
            "edge_end": 0.80,
            "edge_gamma": 1.0,
            "max_alpha": 0.50,
            "darkness_start": 0.80,
            "darkness_strength": 1.0,
            "body_scale": 0.80,
        },
        "crisp": {
            "edge_start": 0.38,
            "edge_end": 0.86,
            "edge_gamma": 1.55,
            "max_alpha": 0.30,
            "darkness_start": 0.84,
            "darkness_strength": 0.70,
            "body_scale": 0.88,
        },
    }

    def __init__(
        self,
        neuron_trees=None,
        title="Neuron 3D Visualizer",
        show=True,
        load_default_brain=True,
        atlas_path=None,
        ontology_path=None,
        brain_style="shell",
    ):
        self.atlas_path = atlas_path
        self._atlas_load_arg = AUTO_ATLAS_PATH if atlas_path is None else atlas_path
        self.ontology_path = ontology_path
        self.brain_style = brain_style

        self.color_map = {
            "soma": (1.0, 0.25, 0.25, 1.0),
            "axon": (0.0, 1.0, 1.0, 1.0),
            "dendrite": (0.0, 0.85, 0.25, 1.0),
            "default": (0.0, 1.0, 1.0, 1.0),
            "brain_model": (0.92, 0.92, 0.92, 1.0),
        }
        self.neuron_colors = [
            (1.0, 0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0, 1.0),
            (0.0, 0.4, 1.0, 1.0),
            (1.0, 1.0, 0.0, 1.0),
            (1.0, 0.0, 1.0, 1.0),
            (0.0, 1.0, 1.0, 1.0),
            (1.0, 0.5, 0.0, 1.0),
            (0.5, 0.0, 1.0, 1.0),
        ]
        self._use_neuron_palette = False
        self.brain_shell_preset = "classic"
        self.brain_shell_params = dict(self.BRAIN_SHELL_PRESETS[self.brain_shell_preset])

        self.canvas = scene.SceneCanvas(keys="interactive", title=title, bgcolor="black")
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.cameras.TurntableCamera(
            fov=45.0,
            distance=1000,
            elevation=30,
            azimuth=30,
            up="+z",
        )
        self.default_camera_azimuth = float(self.view.camera.azimuth)
        self.default_camera_elevation = float(self.view.camera.elevation)
        self.view.camera.viewbox.events.mouse_wheel.connect(self._on_mouse_wheel)
        self.axis = scene.visuals.XYZAxis(parent=self.view.scene)

        self.neuron_trees = []
        self.neuron_visibility = []
        self.soma_visuals = []
        self.axon_visuals = []
        self.dendrite_visuals = []
        self.highlight_visuals = []
        self.brain_mesh = None
        self.brain_shell_filter = None
        self.camera_center = "root"
        self.root_brain_obj_path = Path(__file__).resolve().parents[3] / "data" / "local" / "allobj" / "997.obj"
        self.root_anchor_center = None
        self.root_anchor_radius = None

        self._brain_region = None
        self._region_descendant_cache = {}
        self._region_segment_rules = []
        self._region_segment_lookup = {}
        self._region_segment_rule_lookup = {}
        self.axon_region_tolerance_um = 0
        self._ensure_root_anchor_reference()

        if load_default_brain:
            self._load_default_brain_model()

        if neuron_trees:
            self.set_neuron_trees(neuron_trees)

        if show:
            self.show()

    @property
    def lines_visuals(self):
        """Backward-compatible alias for the axon layer."""
        return self.axon_visuals

    @staticmethod
    def _ensure_rgba(color_value, fallback_alpha=1.0):
        if color_value is None:
            return (1.0, 1.0, 1.0, float(fallback_alpha))
        if len(color_value) == 4:
            return tuple(float(v) for v in color_value)
        return (
            float(color_value[0]),
            float(color_value[1]),
            float(color_value[2]),
            float(fallback_alpha),
        )

    def _on_mouse_wheel(self, event):
        """Keep the wheel callback as an extension point."""
        return None

    def set_default_camera_view(self, azimuth=None, elevation=None):
        """Update the stored default camera orientation."""
        if azimuth is not None:
            self.default_camera_azimuth = float(azimuth)
        if elevation is not None:
            self.default_camera_elevation = float(elevation)

    def set_named_camera_view(self, view_name, remember_as_default=False):
        """Set a named camera orientation. Optionally store it as the default view."""
        camera = self.view.camera

        view_lookup = {
            "anterior": (0.0, 0.0),
            "posterior": (180.0, 0.0),
            "left": (90.0, 0.0),
            "right": (-90.0, 0.0),
            "dorsal": (0.0, 90.0),
            "ventral": (0.0, -90.0),
        }
        if view_name not in view_lookup:
            raise ValueError(f"Unknown camera view: {view_name}")

        azimuth, elevation = view_lookup[view_name]
        camera.azimuth = azimuth
        camera.elevation = elevation
        if remember_as_default:
            self.set_default_camera_view(azimuth=azimuth, elevation=elevation)
        self.canvas.update()

    def reset_camera_to_default_view(self):
        """Reset camera to the stored default orientation and the fixed root anchor."""
        self.view.camera.azimuth = self.default_camera_azimuth
        self.view.camera.elevation = self.default_camera_elevation
        self._reset_view()
        self.canvas.update()

    def get_brain_shell_params(self):
        """Return the current shell tuning parameters."""
        return dict(self.brain_shell_params)

    def set_brain_shell_style(self, preset=None, **kwargs):
        """
        Update shell transparency and edge feel without reloading the mesh.

        Useful knobs:
        - `edge_start`: where the shell starts to appear
        - `edge_end`: where the shell reaches its strongest opacity
        - `max_alpha`: strongest edge opacity
        - `edge_gamma`: make the shell softer or thinner
        - `darkness_start`: when edge darkening starts
        - `darkness_strength`: how much the edge darkens
        - `body_scale`: base brightness of the shell
        """
        if preset is not None:
            if preset not in self.BRAIN_SHELL_PRESETS:
                raise ValueError(f"Unknown brain shell preset: {preset}")
            self.brain_shell_preset = preset
            self.brain_shell_params = dict(self.BRAIN_SHELL_PRESETS[preset])

        for key, value in kwargs.items():
            if key not in self.brain_shell_params:
                raise ValueError(f"Unknown brain shell parameter: {key}")
            self.brain_shell_params[key] = float(value)

        if self.brain_shell_filter is not None:
            self._apply_brain_shell_params_to_filter(self.brain_shell_filter)
            self.canvas.update()

    def _default_visibility_state(self):
        return {"soma": True, "axon": True, "dendrite": True}

    def _ensure_visibility_state(self, neuron_index):
        while len(self.neuron_visibility) <= neuron_index:
            self.neuron_visibility.append(self._default_visibility_state())

    def _get_region_tree(self):
        if self._brain_region is None:
            self._brain_region = BrainRegion(ontology_path=self.ontology_path)
        return self._brain_region

    def _get_region_descendant_ids(self, region_name):
        if region_name in self._region_descendant_cache:
            return self._region_descendant_cache[region_name]

        region_tree = self._get_region_tree()
        region = region_tree.getRegion(name=region_name)
        if region is None:
            raise KeyError(f"Unknown brain region acronym: {region_name}")

        descendant_ids = [int(region.ID)]
        region.getChildList(descendant_ids, result="id")
        descendant_ids = {int(region_id) for region_id in descendant_ids}
        self._region_descendant_cache[region_name] = descendant_ids
        return descendant_ids

    def _rebuild_region_segment_lookup(self):
        self._region_segment_lookup = {}
        self._region_segment_rule_lookup = {}
        if not self._region_segment_rules:
            return

        ordered_rules = sorted(
            self._region_segment_rules,
            key=lambda rule: (rule.get("depth", 0), rule.get("order", 0)),
        )
        for rule in ordered_rules:
            for region_id in rule.get("region_ids", []):
                region_id = int(region_id)
                self._region_segment_lookup[region_id] = rule["color"]
                self._region_segment_rule_lookup[region_id] = rule

    def set_neuron_trees(self, neuron_trees):
        """Set the neuron tree(s) to be rendered."""
        if isinstance(neuron_trees, NeuronTree):
            self.neuron_trees = [neuron_trees]
        elif isinstance(neuron_trees, list):
            self.neuron_trees = neuron_trees
        else:
            raise ValueError("neuron_trees must be a NeuronTree instance or a list of NeuronTree instances")

        self.neuron_visibility = [self._default_visibility_state() for _ in self.neuron_trees]
        self._rerender_neurons(reset_view=True)

    def set_neuron_tree(self, neuron_tree):
        """Backward-compatible single-neuron setter."""
        self.set_neuron_trees([neuron_tree])

    def add_neuron_tree(self, neuron_tree):
        """Add one neuron tree to the current scene."""
        self.neuron_trees.append(neuron_tree)
        self.neuron_visibility.append(self._default_visibility_state())
        self._render_single_neuron(neuron_tree, len(self.neuron_trees) - 1)
        self._reset_view()

    def load_swc_files(self, swc_paths):
        """Load multiple SWC files and render them."""
        neuron_trees = []
        for swc_path in swc_paths:
            if os.path.exists(swc_path):
                tree = NeuronTree()
                tree.readFile(swc_path, atlas_path=self._atlas_load_arg)
                neuron_trees.append(tree)
                print(f"Loaded: {swc_path}")
            else:
                print(f"Warning: File not found: {swc_path}")

        if neuron_trees:
            self.set_neuron_trees(neuron_trees)
        else:
            print("No valid SWC files found")

    def _remove_visual(self, visual):
        if visual is not None:
            visual.parent = None

    def _clear_neurons(self):
        for visual in self.soma_visuals:
            self._remove_visual(visual)
        for visual in self.axon_visuals:
            self._remove_visual(visual)
        for visual in self.dendrite_visuals:
            self._remove_visual(visual)
        for visual in self.highlight_visuals:
            self._remove_visual(visual)

        self.soma_visuals = []
        self.axon_visuals = []
        self.dendrite_visuals = []
        self.highlight_visuals = []

    def _rerender_neurons(self, reset_view=False):
        self._clear_neurons()
        self._render_neurons()
        if reset_view:
            self._reset_view()

    def _render_neurons(self):
        for neuron_index, neuron_tree in enumerate(self.neuron_trees):
            self._render_single_neuron(neuron_tree, neuron_index)

    def _render_single_neuron(self, neuron_tree, neuron_index):
        self._ensure_visibility_state(neuron_index)

        soma_visual = self._render_soma(neuron_tree)
        axon_visual = self._render_axon_layer(neuron_tree, neuron_index)
        dendrite_visual = self._render_neurite_layer(
            neuron_tree.dendrite_edges,
            self.color_map["dendrite"],
            width=2.0,
        )
        highlight_visual = None

        self.soma_visuals.append(soma_visual)
        self.axon_visuals.append(axon_visual)
        self.dendrite_visuals.append(dendrite_visual)
        self.highlight_visuals.append(highlight_visual)
        self._apply_visibility_to_index(neuron_index)

    def _render_soma(self, neuron_tree):
        if neuron_tree.root is None:
            return None

        soma = neuron_tree.root
        soma_pos = np.array(soma.xyz, dtype=np.float32)
        soma_radius = soma.ratio if soma.ratio > 0 else neuron_tree.somaRadius
        soma_color = self._ensure_rgba(self.color_map["soma"])

        soma_visual = scene.visuals.Sphere(
            radius=soma_radius,
            color=soma_color,
            parent=self.view.scene,
        )
        soma_visual.transform = visuals.transforms.STTransform(translate=soma_pos)
        return soma_visual

    def _get_axon_color(self, neuron_index):
        if self._use_neuron_palette and self.neuron_colors:
            return self._ensure_rgba(self.neuron_colors[neuron_index % len(self.neuron_colors)])
        return self._ensure_rgba(self.color_map.get("axon", self.color_map["default"]))

    def _edge_entries_to_line_visual(self, edge_entries, width):
        all_vertices = []
        all_connections = []
        all_colors = []
        vertex_count = 0

        for edge, edge_color in edge_entries:
            if edge is None or len(edge.data) < 2:
                continue

            edge_vertices = np.array([point.xyz for point in edge.data], dtype=np.float32)
            if len(edge_vertices) < 2:
                continue

            connections = np.column_stack(
                (
                    np.arange(vertex_count, vertex_count + len(edge_vertices) - 1),
                    np.arange(vertex_count + 1, vertex_count + len(edge_vertices)),
                )
            )

            all_vertices.append(edge_vertices)
            all_connections.append(connections)
            all_colors.extend([self._ensure_rgba(edge_color)] * len(edge_vertices))
            vertex_count += len(edge_vertices)

        if not all_vertices or not all_connections:
            return None

        vertices = np.vstack(all_vertices)
        connections = np.vstack(all_connections)
        colors = np.array(all_colors, dtype=np.float32)

        return scene.visuals.Line(
            pos=vertices,
            connect=connections,
            color=colors,
            width=width,
            antialias=True,
            method="gl",
            parent=self.view.scene,
        )

    def _render_neurite_layer(self, edges, color_value, width):
        edge_entries = [(edge, color_value) for edge in edges if edge and len(edge.data) >= 2]
        return self._edge_entries_to_line_visual(edge_entries, width=width)

    def _render_axon_layer(self, neuron_tree, neuron_index):
        base_color = self._get_axon_color(neuron_index)
        if not self._region_segment_lookup:
            return self._render_neurite_layer(neuron_tree.axon_edges, base_color, width=2.0)

        edge_entries = [
            (
                edge,
                [
                    self._get_point_axon_color(neuron_tree, point, base_color)
                    for point in edge.data
                ],
            )
            for edge in neuron_tree.axon_edges
            if edge and len(edge.data) >= 2
        ]
        return self._point_color_entries_to_line_visual(edge_entries, width=2.0)

    def _point_color_entries_to_line_visual(self, edge_entries, width):
        all_vertices = []
        all_connections = []
        all_colors = []
        vertex_count = 0

        for edge, point_colors in edge_entries:
            if edge is None or len(edge.data) < 2:
                continue

            edge_vertices = np.array([point.xyz for point in edge.data], dtype=np.float32)
            if len(edge_vertices) < 2:
                continue

            connections = np.column_stack(
                (
                    np.arange(vertex_count, vertex_count + len(edge_vertices) - 1),
                    np.arange(vertex_count + 1, vertex_count + len(edge_vertices)),
                )
            )
            colors = [self._ensure_rgba(color) for color in point_colors]

            all_vertices.append(edge_vertices)
            all_connections.append(connections)
            all_colors.extend(colors)
            vertex_count += len(edge_vertices)

        if not all_vertices or not all_connections:
            return None

        return scene.visuals.Line(
            pos=np.vstack(all_vertices),
            connect=np.vstack(all_connections),
            color=np.array(all_colors, dtype=np.float32),
            width=width,
            antialias=True,
            method="gl",
            parent=self.view.scene,
        )

    def _get_point_axon_color(self, neuron_tree, point, base_color):
        exact_color = self._get_exact_region_color(point)
        if exact_color is not None:
            return exact_color

        if self.axon_region_tolerance_um <= 0:
            return base_color

        tolerance_cache = getattr(neuron_tree, "_axon_region_tolerance_cache", {})
        point_region_ids = tolerance_cache.get(self.axon_region_tolerance_um, {}).get(point.index, set())
        best_rule = None
        for region_id in point_region_ids:
            rule = self._region_segment_rule_lookup.get(int(region_id))
            if rule is None:
                continue
            if best_rule is None or (rule["depth"], rule["order"]) >= (best_rule["depth"], best_rule["order"]):
                best_rule = rule

        if best_rule is not None:
            return best_rule["color"]
        return base_color

    def _get_exact_region_color(self, point):
        region_id = point.pixelvalue
        if region_id is None:
            return None
        return self._region_segment_lookup.get(int(region_id))

    def _render_highlight_layer(self, neuron_tree):
        if not self._region_segment_lookup:
            return None

        edge_entries = []
        region_subedges = neuron_tree.get_region_subedge_objects()
        for region_id, edges in region_subedges.items():
            highlight_color = self._region_segment_lookup.get(int(region_id)) if region_id is not None else None
            if highlight_color is None:
                continue
            for edge in edges:
                if getattr(edge, "neurite_type", None) != "axon":
                    continue
                edge_entries.append((edge, highlight_color))

        return self._edge_entries_to_line_visual(edge_entries, width=4.0)

    def _apply_visibility_to_index(self, neuron_index):
        if neuron_index >= len(self.neuron_visibility):
            return

        state = self.neuron_visibility[neuron_index]

        if neuron_index < len(self.soma_visuals) and self.soma_visuals[neuron_index] is not None:
            self.soma_visuals[neuron_index].visible = state["soma"]

        if neuron_index < len(self.axon_visuals) and self.axon_visuals[neuron_index] is not None:
            self.axon_visuals[neuron_index].visible = state["axon"]

        if neuron_index < len(self.dendrite_visuals) and self.dendrite_visuals[neuron_index] is not None:
            self.dendrite_visuals[neuron_index].visible = state["dendrite"]

        if neuron_index < len(self.highlight_visuals) and self.highlight_visuals[neuron_index] is not None:
            self.highlight_visuals[neuron_index].visible = state["axon"]

    def _load_default_brain_model(self):
        """Load the default brain shell model."""
        brain_obj_path = self.root_brain_obj_path
        if not brain_obj_path.exists():
            print(f"Warning: Default brain model file does not exist '{brain_obj_path}'")
            return False

        self.camera_center = "root"
        success = self.load_brain_model(str(brain_obj_path), color=self.color_map["brain_model"], scale=1.0)
        if success:
            self._reset_view()
        return success

    def _ensure_root_anchor_reference(self):
        """
        Cache the root-brain center and radius from 997.obj.

        The center uses the full-brain bounding box center, which matches the
        "root brain outline center" concept better than the raw vertex mean.
        """
        if self.root_anchor_center is not None and self.root_anchor_radius is not None:
            return

        if not self.root_brain_obj_path.exists():
            return

        try:
            vertices, _, _, _ = io.read_mesh(str(self.root_brain_obj_path))
        except Exception as exc:  # pragma: no cover
            print(f"Warning: failed to read root brain mesh for camera anchor: {exc}")
            return

        vertices = np.asarray(vertices, dtype=np.float32)
        if vertices.size == 0:
            return

        mins = vertices.min(axis=0)
        maxs = vertices.max(axis=0)
        self.root_anchor_center = ((mins + maxs) / 2.0).astype(np.float32)
        self.root_anchor_radius = float(np.max(np.linalg.norm(vertices - self.root_anchor_center, axis=1)))

    def get_root_anchor_center(self):
        """Return the fixed camera anchor center based on the root brain outline."""
        self._ensure_root_anchor_reference()
        if self.root_anchor_center is None:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        return self.root_anchor_center.copy()

    def _collect_camera_points(self):
        """Collect scene points used to choose distance while keeping the center fixed."""
        point_sets = []

        if self.brain_mesh is not None and getattr(self.brain_mesh, "visible", True) and hasattr(self.brain_mesh, "mesh_data"):
            try:
                vertices = self.brain_mesh.mesh_data.get_vertices()
                if hasattr(self.brain_mesh, "transform") and self.brain_mesh.transform is not None:
                    transformed_vertices = self.brain_mesh.transform.map(vertices)
                    points = transformed_vertices[:, :3] if transformed_vertices.shape[1] > 3 else transformed_vertices
                else:
                    points = vertices
                if len(points) > 0:
                    point_sets.append(np.asarray(points, dtype=np.float32))
            except Exception:
                pass

        for neuron_tree in self.neuron_trees:
            if neuron_tree.points:
                point_sets.append(np.asarray([point.xyz for point in neuron_tree.points], dtype=np.float32))

        if not point_sets:
            return None

        return np.vstack(point_sets)

    def _apply_brain_shell_params_to_filter(self, shell_filter):
        shell_filter.edge_start = self.brain_shell_params["edge_start"]
        shell_filter.edge_end = self.brain_shell_params["edge_end"]
        shell_filter.edge_gamma = self.brain_shell_params["edge_gamma"]
        shell_filter.max_alpha = self.brain_shell_params["max_alpha"]
        shell_filter.darkness_start = self.brain_shell_params["darkness_start"]
        shell_filter.darkness_strength = self.brain_shell_params["darkness_strength"]
        shell_filter.body_scale = self.brain_shell_params["body_scale"]

    def _build_brain_visual(self, vertices, faces, rgba_color):
        brain_mesh = scene.visuals.Mesh(
            vertices=vertices,
            faces=faces,
            color=rgba_color,
            shading=None,
            parent=self.view.scene,
        )
        brain_mesh.set_gl_state("translucent", depth_test=False, cull_face=False)

        self.brain_shell_filter = None
        if self.brain_style == "shell":
            self.brain_shell_filter = BrainShellFilter(alpha_scale=rgba_color[3])
            self._apply_brain_shell_params_to_filter(self.brain_shell_filter)
            brain_mesh.attach(self.brain_shell_filter)

        return brain_mesh

    def load_brain_model(self, obj_path, color=None, scale=1.0, translate=(0, 0, 0), opacity=0.2):
        """Load and render a brain OBJ model."""
        if not os.path.exists(obj_path):
            print(f"Error: OBJ file does not exist '{obj_path}'")
            return False

        try:
            vertices, faces, _, _ = io.read_mesh(obj_path)

            if self.brain_mesh is not None:
                self._remove_visual(self.brain_mesh)
                self.brain_mesh = None
                self.brain_shell_filter = None

            base_color = self.color_map["brain_model"] if color is None else color
            rgba_color = self._ensure_rgba(base_color, fallback_alpha=opacity)

            self.brain_mesh = self._build_brain_visual(vertices, faces, rgba_color)
            self.brain_mesh.transform = visuals.transforms.STTransform(
                scale=(scale, scale, scale),
                translate=translate,
            )
            return True

        except Exception as exc:
            print(f"Error loading OBJ file: {exc}")
            return False

    def _reset_view(self):
        """Reset camera while keeping the anchor fixed at the root brain center."""
        center = self.get_root_anchor_center()
        points = self._collect_camera_points()

        if points is None or len(points) == 0:
            radius = self.root_anchor_radius if self.root_anchor_radius is not None else 1000.0
        else:
            radius = float(np.max(np.linalg.norm(points - center, axis=1)))
            if self.root_anchor_radius is not None:
                radius = max(radius, self.root_anchor_radius * 0.06)

        self.view.camera.center = center
        self.view.camera.scale_factor = radius * 2
        self.view.camera.distance = radius * 3

    def export_html(self, output_dir, scene_name="scene", include_brain=True):
        """Export the current scene to a Plotly HTML viewer."""
        from ..exporter.plotly_exporter import export_plotly_html

        os.makedirs(output_dir, exist_ok=True)

        brain_vertices = None
        brain_faces = None
        if include_brain and self.brain_mesh is not None and hasattr(self.brain_mesh, "mesh_data"):
            try:
                brain_vertices = self.brain_mesh.mesh_data.get_vertices()
                brain_faces = self.brain_mesh.mesh_data.get_faces()
            except Exception as exc:  # pragma: no cover
                print(f"Warning: 无法获取脑区网格数据: {exc}")

        return export_plotly_html(
            neuron_tree=self.neuron_trees[0] if self.neuron_trees else None,
            neuron_trees=self.neuron_trees,
            brain_mesh_vertices=brain_vertices,
            brain_mesh_faces=brain_faces,
            output_dir=output_dir,
            scene_name=scene_name,
        )

    def set_color_map(self, color_map):
        """Update part colors and rerender neurons safely."""
        self.color_map.update(color_map)

        if self.neuron_trees:
            self._rerender_neurons(reset_view=False)

        if self.brain_mesh is not None and "brain_model" in color_map:
            brain_rgba = self._ensure_rgba(self.color_map["brain_model"])
            self.brain_mesh.color = brain_rgba
            if self.brain_shell_filter is not None:
                self.brain_shell_filter.alpha_scale = brain_rgba[3]
                self._apply_brain_shell_params_to_filter(self.brain_shell_filter)

    def set_neuron_colors(self, colors):
        """Set per-neuron base colors for the axon layer."""
        self.neuron_colors = colors
        self._use_neuron_palette = True
        if self.neuron_trees:
            self._rerender_neurons(reset_view=False)

    def set_region_segment_colors(self, region_colors, neurite="axon"):
        """Highlight continuous neurite subsegments inside target regions."""
        if neurite != "axon":
            raise ValueError("Version 1 only supports neurite='axon'")

        rules = []
        for order, (region_name, color_value) in enumerate(region_colors.items()):
            try:
                region_ids = self._get_region_descendant_ids(region_name)
            except KeyError as exc:
                print(f"Warning: {exc}")
                continue

            region = self._get_region_tree().getRegion(name=region_name)
            rules.append(
                {
                    "region_ids": region_ids,
                    "color": self._ensure_rgba(color_value),
                    "depth": region.st_level or 0,
                    "order": order,
                }
            )

        self.set_region_segment_rules(rules)

    def set_region_segment_rules(self, rules, tolerance_um=0):
        """
        Highlight axon subsegments with explicit region-id rules.

        Later and deeper rules overwrite earlier broader rules when they touch
        the same region id. This lets a broad area color coexist with finer
        child-region colors.
        """
        normalized_rules = []
        for order, rule in enumerate(rules):
            if not rule.get("visible", True):
                continue

            region_ids = rule.get("region_ids", [])
            normalized_ids = {int(region_id) for region_id in region_ids if region_id is not None}
            if not normalized_ids:
                continue

            normalized_rules.append(
                {
                    "region_ids": normalized_ids,
                    "color": self._ensure_rgba(rule.get("color")),
                    "depth": int(rule.get("depth", 0) or 0),
                    "order": int(rule.get("order", order)),
                }
            )

        self._region_segment_rules = normalized_rules
        self.axon_region_tolerance_um = int(tolerance_um or 0)
        self._rebuild_region_segment_lookup()
        if self.neuron_trees:
            self._rerender_neurons(reset_view=False)

    def clear_region_segment_colors(self):
        """Remove all region-based highlight overlays."""
        self._region_segment_rules = []
        self._region_segment_lookup = {}
        if self.neuron_trees:
            self._rerender_neurons(reset_view=False)

    def set_brain_model_visibility(self, visible=True):
        """Show or hide the brain mesh."""
        if self.brain_mesh is not None:
            self.brain_mesh.visible = visible

    def set_neuron_visibility(self, show_soma=True, show_axon=True, show_dendrite=True, neuron_index=None):
        """Control soma, axon and dendrite visibility independently."""
        if neuron_index is not None:
            if 0 <= neuron_index < len(self.neuron_trees):
                self.neuron_visibility[neuron_index] = {
                    "soma": bool(show_soma),
                    "axon": bool(show_axon),
                    "dendrite": bool(show_dendrite),
                }
                self._apply_visibility_to_index(neuron_index)
            return

        for index in range(len(self.neuron_trees)):
            self.neuron_visibility[index] = {
                "soma": bool(show_soma),
                "axon": bool(show_axon),
                "dendrite": bool(show_dendrite),
            }
            self._apply_visibility_to_index(index)

    def _render_neuron(self):
        """Backward-compatible render entry."""
        if self.neuron_trees:
            self._rerender_neurons(reset_view=False)

    def show(self):
        self.canvas.show()

    def run(self):
        app.run()

    def close(self):
        self.canvas.close()


if __name__ == "__main__":
    demo_path = Path(__file__).resolve().parents[3] / "data" / "local" / "swcdata" / "RE" / "211975_029.swc"
    tree = NeuronTree()
    tree.readFile(str(demo_path), atlas_path=AUTO_ATLAS_PATH)

    viewer = NeuronViewer(tree, title="Neuron 3D Visualizer", load_default_brain=True)
    viewer.set_region_segment_colors({"HPF": (1.0, 0.0, 1.0, 1.0)})
    viewer.run()
