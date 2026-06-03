import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import copy
import pickle
import gc
import inspect
import nrrd

# Corrected import for the new structure
from ..utils import atlas

AUTO_ATLAS_PATH = "__auto__"
DEFAULT_ATLAS_PATH = AUTO_ATLAS_PATH

DENDRITE_POINT_TYPES = {3, 4}
AXON_RENDER_POINT_TYPES = {0, 1, 2, 10, 11, 12}


def _normalize_atlas_path(atlas_path):
    """Resolve the atlas path while keeping `None` as an explicit skip signal."""
    if atlas_path == AUTO_ATLAS_PATH:
        return atlas.resolve_annotation_path()
    return atlas_path


def _split_swc_fields(line, spliter=' '):
    """Split an SWC line robustly for both normal spaces and custom separators."""
    stripped = line.strip()
    if not stripped:
        return []
    if spliter is None or spliter == ' ' or str(spliter).isspace():
        return stripped.split()
    return [part for part in stripped.split(spliter) if part]


class Point:
    """Represents a single point in a neuron structure."""

    def __init__(self, point_data):
        self.index = int(point_data[0])
        self.type = int(point_data[1])
        self.x = float(point_data[2])
        self.y = float(point_data[3])
        self.z = float(point_data[4])
        self.ratio = float(point_data[5])
        self.parentIndex = int(point_data[6])
        self.xyz = np.array([np.float32(point_data[2]), np.float32(point_data[3]), np.float32(point_data[4])])
        
        # Structural attributes
        self.parent = None
        self.children = []
        
        # Analysis attributes
        self.pixelvalue = None  # To be filled by analysis functions
        self.strahler = 0
        self.region_name = None  # For region mapping

    def __str__(self):
        return f"{self.index},{self.type},{self.x},{self.y},{self.z},{self.ratio},{self.parentIndex}"

    def distance_to(self, other_point):
        """Calculates Euclidean distance to another point."""
        return np.linalg.norm(self.xyz - other_point.xyz)


class Edge:
    """Represents a continuous sequence of points, forming a branch segment."""
    
    def __init__(self, start_point=None):
        self.data = [start_point] if start_point else []
        self.parent = None
        self.children = []
        self.length = 0
        self.len = 0  # Alternative length attribute for compatibility
        self.order = -1
        self.angle = 0
        self.maxDepth = -1
        self.maxLength = -1
        self.pointsarray = []  # For compatibility with original code
        self.neurite_type = None
        self.region_id = None

    def addPoint(self, point):
        """Adds a point to the edge."""
        self.data.append(point)

    def _update_points_array(self):
        """Converts the list of Point objects into a NumPy array for efficient access."""
        if self.data:
            self.pointsarray = np.array([p.xyz for p in self.data])
        else:
            self.pointsarray = np.empty((0, 3))

    def getLength(self):
        """Calculates the total length of the edge."""
        if self.len == 0 and len(self.data) > 1:
            for i in range(len(self.data) - 1):
                self.len += np.linalg.norm(np.array(self.data[i].xyz) - np.array(self.data[i+1].xyz))
        self.length = self.len  # Keep both for compatibility
        return self.len

    def get_midpoint(self):
        """Gets the geometric midpoint of the edge."""
        if not self.data:
            return None
        return self.data[len(self.data) // 2]


class NeuronTree:
    """A comprehensive neuron structure for loading, parsing, and analyzing SWC data."""

    @staticmethod
    def classify_point_type(point_type):
        """Classify a raw SWC point type into a render-side neurite role."""
        point_type = int(point_type)
        if point_type in DENDRITE_POINT_TYPES:
            return "dendrite"
        if point_type in AXON_RENDER_POINT_TYPES:
            return "axon"
        return "axon"

    @classmethod
    def is_dendrite_type(cls, point_type):
        return cls.classify_point_type(point_type) == "dendrite"

    @classmethod
    def is_axon_render_type(cls, point_type):
        return cls.classify_point_type(point_type) == "axon"

    @classmethod
    def classify_segment_points(cls, points):
        """Use the tail point to classify a split segment with overlap points."""
        if not points:
            return None
        return cls.classify_point_type(points[-1].type)
    
    def __init__(self):
        # Core data
        self.neuronID = ""
        self.swc = {}          # Raw data: dictionary mapping index to Point object
        self.atlas_data = None # Atlas data for pixel values
        
        # Parsed structural components
        self.points = []       # List of all Point objects
        self.edges = [] # All axon edges of neuron
        self.root = None
        self.dendrites = []
        self.terminals = []
        self.rootAxonEdge = None
        
        # Type-specific components (按类型分类的结构组件)
        self.axon_points = []      # 轴突点集 (type=2)
        self.dendrite_points = []  # 树突点集 (type=3,4)
        self.axon_edges = []       # 轴突边集
        self.dendrite_edges = []   # 树突边集
        
        # Analysis results
        self.terminalpixel = {}    # Terminal points grouped by pixel value
        self.regionEdges = {}      # Edges grouped by region
        self.pixelEdges = {}  
        self.bonedges = []      # Edges that have got out of effective projection edges in terminal
        self.terminaledges = {}    # Terminal edges(effective projection edges) grouped by region
        self.terminalpoints = {}   # Terminal points grouped by region
        self.branchpoints = {}     # Branch points grouped by region
        self.pointsPV = {}         # Points grouped by pixel value
        self.region_subedge_objects = {}  # Render-side continuous subedges grouped by region
        
        # Display and analysis attributes
        self.xyz = []              # All xyz coordinates
        self.somaRadius = 200
        self.maxOrder = -1
        
        # Info and hierarchy (for compatibility)
        self.infodct = {}  # Will be populated if needed

    @classmethod
    def from_file(cls, filename, spliter=' ', atlas_path=DEFAULT_ATLAS_PATH):
        """Creates a NeuronTree instance directly from an SWC file."""
        tree = cls()
        tree.readFile(filename, spliter, atlas_path=atlas_path)
        return tree

    def clone(self):
        """Creates a deep, independent copy of the NeuronTree instance."""
        new_tree = NeuronTree()
        new_tree.neuronID = self.neuronID
        
        # Deep copy the dictionary of Point objects, which is the raw data
        new_tree.swc = copy.deepcopy(self.swc)
        
        # Copy atlas data
        new_tree.atlas_data = self.atlas_data

        # Re-build all internal structures and relationships from the copied data
        new_tree.parseswc()
        
        # Copy simple attributes that aren't part of parsing
        new_tree.somaRadius = self.somaRadius
        new_tree.infodct = self.infodct.copy()
        
        return new_tree

    def readSWC(self, swc, atlas_path=DEFAULT_ATLAS_PATH):
        """Reads SWC data from a string."""
        swclines = swc.split('\n')
        for line in swclines:
            if len(line) == 0 or line[0] == '#' or line[0] == '\r':
                continue
            p = list(map(float, _split_swc_fields(line)))
            self.swc[int(p[0])] = Point(p)
        
        # Load atlas data
        resolved_atlas_path = _normalize_atlas_path(atlas_path)
        if resolved_atlas_path is not None:
            self._load_atlas_data(resolved_atlas_path)
        
        self.parseswc()

    def readFile(self, filename, spliter=' ', atlas_path=DEFAULT_ATLAS_PATH):
        """Reads an SWC file and populates the `swc` dictionary."""
        self.neuronID = os.path.basename(filename)
        self.swc = {}
        with open(filename, "r") as f:
            for line in f:
                if line.strip() and not line.startswith('#'):
                    parts = _split_swc_fields(line, spliter=spliter)
                    p_index = int(parts[0])
                    self.swc[p_index] = Point(parts)
        
        # Load atlas data only if atlas_path is provided and atlas_data is not already set
        resolved_atlas_path = _normalize_atlas_path(atlas_path)
        if resolved_atlas_path is not None and self.atlas_data is None:
            self._load_atlas_data(resolved_atlas_path)

        self.parseswc()

    def _load_atlas_data(self, atlas_path):
        """
        静默加载brain atlas数据，只在异常时输出信息
        """
        if not os.path.exists(atlas_path):
            raise FileNotFoundError(f"Atlas data file not found at {atlas_path}")
        
        try:
            if atlas_path.endswith('.nrrd'):
                cache_path = atlas_path.replace('.nrrd', '_cache.pkl')
                
                # 尝试从缓存加载
                if (os.path.exists(cache_path) and 
                    os.path.getmtime(cache_path) > os.path.getmtime(atlas_path)):
                    try:
                        with open(cache_path, 'rb') as f:
                            self.atlas_data = pickle.load(f)
                        return
                    except Exception:
                        pass  # 缓存失败，继续从NRRD加载
                
                # 从NRRD文件加载
                self.atlas_data, _ = nrrd.read(atlas_path)
                
                # 尝试创建缓存（失败也不报错）
                try:
                    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                    with open(cache_path, 'wb') as f:
                        pickle.dump(self.atlas_data, f, protocol=pickle.HIGHEST_PROTOCOL)
                except Exception:
                    pass
                        
            elif atlas_path.endswith('.pkl'):
                with open(atlas_path, 'rb') as f:
                    self.atlas_data = pickle.load(f)
            else:
                raise ValueError(f"Unsupported atlas file format: {atlas_path}")
                
        except Exception as e:
            print(f"Error loading atlas data from {atlas_path}: {e}")
            raise

    def parseswc(self):
        """
        (Re)builds the entire tree structure from the `self.swc` dictionary.
        This method is idempotent and ensures a consistent state.
        """
        # 1. Reset all structural attributes to ensure a clean slate
        self.root = None
        self.points = list(self.swc.values())
        self.edges = []
        self.dendrites = []
        self.terminals = []
        self.rootAxonEdge = None
        self.xyz = []
        self.terminalpixel = {}
        self.regionEdges = {}
        self.pixelEdges = {}
        self.bonedges = []
        self.terminaledges = {}
        self.terminalpoints = {}
        self.branchpoints = {}
        self.pointsPV = {}
        self.region_subedge_objects = {}
        
        # Reset type-specific components
        self.axon_points = []
        self.dendrite_points = []
        self.axon_edges = []
        self.dendrite_edges = []

        # 2. Build xyz list and establish parent-child links
        if not self.swc: 
            return

        for point in self.points:
            self.xyz.append(point.xyz)
            point.parent = None
            point.children = []  # Reset children from any previous parse
            if point.parentIndex == -1:
                if self.root is None:
                    self.root = point

        # Assign pixel values if atlas is loaded
        if self.atlas_data is not None:
            self.set_point_pixel_values(self.atlas_data)
        elif hasattr(self, 'infodct') and self.infodct:
            self.getPointPixelvalue(dct=self.infodct)

        # 3. Build parent-child relationships
        for point in self.points:
            if point.parentIndex != -1 and self.swc.get(point.parentIndex) is not None:
                point.parent = self.swc[int(point.parentIndex)]
                point.parent.children.append(point)
        
        if not self.root and self.points:
            # Fallback for files with no explicit root
            self.root = self.points[0] 
        elif not self.root:
            return # Cannot proceed

        # 4. Build Edge objects
        self.getEdges()
        
        # 5. Process edges and identify structures
        for edge in self.edges:
            edge.children = []
            edge.parent = None
            edge.neurite_type = self.classify_segment_points(edge.data)
            edge.region_id = edge.data[-1].pixelvalue if edge.data else None

            # Check for root axon edge
            if (self.rootAxonEdge is None and 
                (edge.data[0] == self.root or self.is_dendrite_type(edge.data[0].type)) and 
                edge.neurite_type == "axon"):
                self.rootAxonEdge = edge
            
            # Identify terminals
            if len(edge.data[len(edge.data) - 1].children) == 0:
                self.terminals.append(edge.data[len(edge.data) - 1])
            
            # Build points array for visualization
            edge.pointsarray = []
            for point in edge.data:
                edge.pointsarray.append(point.xyz)
            edge.pointsarray = np.array(edge.pointsarray)

        # 6. Build edge hierarchy
        for edge in self.edges:
            for tail in edge.data[len(edge.data) - 1].children:
                for edge0 in self.edges:
                    if len(edge0.data) > 1 and tail == edge0.data[1]:
                        edge.children.append(edge0)
                        edge0.parent = edge

        # 7. Build pixel-based groupings
        self.getPixelEdges()

        # 8. Build terminal edges
        self.getRegionTerminalEdges()
        
        # 9. Build type-specific components
        self._build_type_specific_components()

    def getEdges(self):
        """Builds edges using the original algorithm from SwcLoader.py."""
        if not self.root:
            return
            
        start = self.swc[list(self.swc.keys())[0]]
        if len(start.children):
            self.getEdge(start)

    def getEdge(self, start):
        """
        Recursive method to build edges based on topological branching only.
        Each edge represents a continuous path between branching points.
        
        An edge ends when:
        1. Reaching a terminal point (no children)
        2. Reaching a branching point (>1 children)
        
        Note: This method generates edges where the first point of each edge
        is also added to the previous edge's point list for drawing continuity.
        """
        for p in start.children:
            edge = Edge(start)
            edgestart = p
            
            # Continue along the path while there's exactly one child (no branching)
            while len(edgestart.children) == 1:
                edge.addPoint(edgestart)
                edgestart = edgestart.children[0]

            # Add the final point (either terminal or branching point)
            if not edge.data or edge.data[-1] is not edgestart:
                edge.addPoint(edgestart)
               
            self.edges.append(edge)
            
            # Recursively process from the end point if it has children
            lastp = edgestart
            self.getEdge(lastp)

    def getPixelEdges(self):
        """Groups edges by their pixel values."""
        self.pixelEdges = {}
        for edge in self.edges:
            if edge.data:
                edgepixel = edge.data[0].pixelvalue
                if edgepixel not in self.pixelEdges:
                    self.pixelEdges[edgepixel] = [edge]
                else:
                    self.pixelEdges[edgepixel].append(edge)

    def getEdgeByTerminal(self, terminal):
        """Finds the edge that contains the given terminal point."""
        for edge in self.edges:
            #if edge.data and edge.data[len(edge.data) - 1] == terminal:
            if edge.data[len(edge.data) - 1] == terminal:
                return edge
        return None

    def getRegionEdges(self):
        """
        Splits edges into sub-edges based on pixel value changes.
        This method provides the pixel-value-based segmentation that was previously
        mixed into the main edge building process.
        
        Creates self.regionEdges: dict mapping pixel_value -> list of point sequences
        """
        subedges = []
        for edge in self.edges:
            if len(edge.data) < 2:
                continue
            start_index = 0  
            for i in range(len(edge.data) - 1):
                if edge.data[i].pixelvalue != edge.data[i+1].pixelvalue:
                    subedge = edge.data[start_index:i + 1]
                    if len(subedge) > 1:
                        subedges.append(subedge)
                    start_index = i
            # Add the final segment
            subedge = edge.data[start_index:]
            if len(subedge) > 1:  # Only add drawable segments
                subedges.append(subedge)

        # Group sub-edges by pixel value
        edge_dct = {}
        for edge_points in subedges:
            if edge_points and len(edge_points) > 1:  # Ensure edge is drawable
                pixel_value = edge_points[-1].pixelvalue
                if pixel_value not in edge_dct:
                    edge_dct[pixel_value] = [edge_points]
                else:
                    edge_dct[pixel_value].append(edge_points)
        self.regionEdges = edge_dct

    def getPixelEdgesAsObjects(self):
        """
        Returns pixel-value-based edge segments as Edge objects.
        This is useful for visualization and analysis that need Edge objects
        rather than raw point sequences.
        
        Returns:
            dict: pixel_value -> list of Edge objects
        """
        return self.get_region_subedge_objects()

    def get_region_subedge_objects(self):
        """
        Return render-side continuous subedges grouped by region id.

        This keeps terminal-edge analysis separate from local region coloring.
        """
        if self.region_subedge_objects:
            return self.region_subedge_objects

        if not self.regionEdges:
            self.getRegionEdges()

        subedge_objects = {}
        for region_id, point_sequences in self.regionEdges.items():
            edge_objects = []
            for point_seq in point_sequences:
                if len(point_seq) < 2:
                    continue
                edge = Edge(point_seq[0])
                for point in point_seq[1:]:
                    edge.addPoint(point)
                edge.region_id = region_id
                edge.neurite_type = self.classify_segment_points(point_seq)
                edge._update_points_array()
                edge.getLength()
                edge_objects.append(edge)
            if edge_objects:
                subedge_objects[region_id] = edge_objects

        self.region_subedge_objects = subedge_objects
        return self.region_subedge_objects

    def getTerminalPixels(self):
        """Groups terminal points by their pixel values."""
        self.terminalpixel = {}
        for point in self.terminals:
            if point.pixelvalue not in self.terminalpixel:
                self.terminalpixel[point.pixelvalue] = [point]
            else:
                self.terminalpixel[point.pixelvalue].append(point)

    def getRegionTerminalEdges(self):
        """
        Groups terminal edges by brain region.
        This function will call getPointPixelvalue() to assign pixelvalue to each point by default.
        
        Return: a dict object where key is pixelvalue and value is list of edges
        """
        self.getTerminalPixels()
        
        edgesinterminal = {} 
        for idx in self.terminalpixel:
            edgesinterminal[idx] = []
            finaledges = []
            for point in self.terminalpixel[idx]:
                edge = self.getEdgeByTerminal(point)
                if edge:
                    finaledges.append(edge)
                    
            for edge in finaledges:
                start = edge
                while True:
                    if start.data[0] != self.root:
                        if (start.parent and 
                            start.parent.data[0].pixelvalue == start.data[0].pixelvalue):
                            if self.classify_segment_points(edge.data) == "dendrite":
                                start = start.parent
                            else:
                                edgesinterminal[idx].append(start)
                                start = start.parent
                        else:
                            edgesinterminal[idx].append(start)
                            break
                    else:
                        break
                    
            edgesinterminal[idx] = list(set(edgesinterminal[idx]))
            
        self.terminaledges = edgesinterminal
        self.getTerminalPoints()
        self.getRideOutTerminal()

    def getRideOutTerminal(self):
        """Removes terminal edges from the main edges list."""
        edge_list = []
        for i in self.terminaledges.values():
            edge_list.extend(list(i))

        self.bonedges = self.edges.copy()
        for i in edge_list:
            if i in self.bonedges:
                self.bonedges.remove(i)

    def getPointPixelvalue(self, dct={}):
        """
        Assigns pixel values to points based on brain atlas data.
        
        Args:
            dct: Dictionary mapping region names to hierarchical structure
        """
        # Use loaded atlas data instead of hardcoded path
        if self.atlas_data is None:
            print("Warning: Atlas data not loaded, assigning default pixel values")
            # Assign default pixel values
            for point in self.points:
                point.pixelvalue = 0
            return

        try:
            # Import BrainRegion - this might need to be adjusted based on your structure
            from ..utils.atlas import BrainRegion
            br = BrainRegion()

            # Prepare target_pv mapping
            target_pv = {}
            for region in dct:
                region_obj = br.getRegion(name=region)
                if region_obj:
                    child_ids = [region_obj.ID]
                    region_obj.getChildList(child_ids, result='id')
                    target_pv[region_obj.ID] = set(child_ids)
        except Exception:
            print("Warning: BrainRegion not available, using simplified pixel assignment")
            target_pv = {}

        # Use the loaded atlas data
        readdata = self.atlas_data

        # Process each point
        points_by_pixelvalue = {}
        for point in self.points:
            # Convert coordinates to pixel indices
            x, y, z = [round(i / 10) for i in point.xyz]
            
            # Ensure coordinates are within bounds
            try:
                pixelvalue = readdata[x, y, z]
            except (IndexError, KeyError):
                pixelvalue = 0

            # Map to hierarchical regions if available
            assigned_pixelvalue = None
            for region_id, children in target_pv.items():
                if pixelvalue in children:
                    assigned_pixelvalue = region_id
                    break

            # Use original pixelvalue if no mapping found
            if assigned_pixelvalue is None:
                assigned_pixelvalue = pixelvalue

            point.pixelvalue = assigned_pixelvalue

            # Update pointsPV dictionary
            if point.pixelvalue not in points_by_pixelvalue:
                points_by_pixelvalue[point.pixelvalue] = [point]
            else:
                points_by_pixelvalue[point.pixelvalue].append(point)

        self.pointsPV = points_by_pixelvalue

    def getTerminalPoints(self):
        """Groups terminal points by their pixel values."""
        self.terminalpoints = {}
        for point in self.terminals:
            if point.pixelvalue not in self.terminalpoints:
                self.terminalpoints[point.pixelvalue] = [point]
            else:
                self.terminalpoints[point.pixelvalue].append(point)

    def getDendrite(self):
        """Identifies dendrite edges."""
        if len(self.dendrites) == 0:
            for edge in self.edges:
                if len(edge.data) > 1 and self.classify_segment_points(edge.data) == "dendrite":
                    self.dendrites.append(edge)

    def plotMPR(self, filename=None):
        """
        Plots Multi-Planar Reconstruction (MPR) of the neuron.
        Creates three orthogonal views: sagittal, coronal, and horizontal.
        """
        dpi = 100
        fig = plt.figure(figsize=(1200/dpi, 400/dpi), dpi=dpi)
        
        # Sagittal view (YZ plane)
        axes0 = plt.subplot(131)
        plt.axis('off')
        axes0.set_xlim(0, 11400)
        axes0.set_ylim(0, 10000)
        fig.patch.set_facecolor('#000000')
        
        # Check if neuron needs mirroring
        mirror = self.root.z < 5700 if self.root else False
        
        for edge in self.edges:
            x, y = [], []
            for p in edge.data:
                z = p.z
                if mirror:
                    z = 11400 - p.z
                x.append(11400 - z)
                y.append(10000 - p.y)
            plt.plot(x, y, 'g-', color='#FFFFFF')
        
        # Plot soma
        if self.root:
            rootz = self.root.z
            if mirror:
                rootz = 11400 - self.root.z
            plt.plot(11400 - rootz, 10000 - self.root.y, 'g,')

        # Coronal view (XZ plane)
        axes1 = plt.subplot(132)
        axes1.set_axis_off()
        axes1.set_xlim(0, 16200)
        axes1.set_ylim(0, 10000)
        fig.patch.set_facecolor('#000000')
        
        for edge in self.edges:
            x, y = [], []
            for p in edge.data:
                x.append(16200 - p.x)
                y.append(10000 - p.y)
            plt.plot(x, y, 'g-', color='#FFFFFF')
        
        if self.root:
            plt.plot(16200 - self.root.x, 10000 - self.root.y, 'g,')

        # Horizontal view (XY plane)
        axes2 = plt.subplot(133)
        plt.axis('off')
        axes2.set_xlim(0, 16200)
        axes2.set_ylim(0, 11400)
        fig.patch.set_facecolor('#000000')
        
        for edge in self.edges:
            x, y = [], []
            for p in edge.data:
                z = p.z
                if mirror:
                    z = 11400 - p.z
                x.append(16200 - p.x)
                y.append(11400 - z)
            plt.plot(x, y, 'g-', color='#FFFFFF')
        
        if self.root:
            rootz = self.root.z if not mirror else 11400 - self.root.z
            plt.plot(16200 - self.root.x, 11400 - rootz, 'g,')

        # Save figure
        fname = filename if filename else "../resource/neuron.png"
        plt.savefig(fname=fname, format="png", bbox_inches='tight')
        
        # Clean up
        fig.clf()
        plt.clf()
        plt.cla()
        plt.close('all')
        plt.close('fig')
        gc.collect()

    # --- ANALYSIS METHODS ---
    # These methods are for analysis and should be called explicitly after loading.

    def set_point_pixel_values(self, region_id_map):
        """Assigns a pixel value (region ID) to each point based on its coordinates."""
        self.pointsPV = {}
        for point in self.points:
            # Scale coordinates to match the atlas resolution (assuming 10um/pixel)
            x = int(point.x / 10)
            y = int(point.y / 10)
            z = int(point.z / 10)
            
            # Check if coordinates are within the bounds of the atlas data
            if (0 <= x < region_id_map.shape[0] and 
                0 <= y < region_id_map.shape[1] and 
                0 <= z < region_id_map.shape[2]):
                point.pixelvalue = region_id_map[x, y, z]
            else:
                point.pixelvalue = 0 # Assign a default value for outside

            if point.pixelvalue not in self.pointsPV:
                self.pointsPV[point.pixelvalue] = [point]
            else:
                self.pointsPV[point.pixelvalue].append(point)

    def map_pixel_ids_to_region_names(self, brain_region_instance, custom_hierarchy_dict=None):
        """
        Assigns region names to each point based on its pre-existing pixel value (ID).
        Optionally maps these regions to a custom super-area hierarchy.
        """
        if custom_hierarchy_dict is None: 
            custom_hierarchy_dict = {}

        for p in self.points:
            if p.pixelvalue is None: 
                continue
            
            region_name = brain_region_instance.getRegionnameFID(p.pixelvalue)
            
            if custom_hierarchy_dict and region_name:
                super_area = atlas.merge_area(brain_region_instance, region_name, custom_hierarchy_dict)
                p.region_name = super_area if super_area else region_name
            else:
                p.region_name = region_name

    def get_region_terminal_edges(self):
        """
        Identifies terminal edges and groups them by brain region ID.
        The region ID is based on the 'pixelvalue' of the terminal point.
        This method populates the `self.terminaledges` dictionary.
        """
        self.getRegionTerminalEdges()
        return self.terminaledges

    def detect_cycles(self):
        """
        Detects cycles in the neuron graph structure using iterative DFS.
        Returns a list of (child, parent) tuples forming back edges.
        """
        visiting, visited, cycles = set(), set(), []
        for point in self.points:
            if point not in visited:
                stack = [(point, iter(point.children))]
                while stack:
                    node, children_iter = stack[-1]
                    if node not in visiting:
                        visiting.add(node)
                    try:
                        child = next(children_iter)
                        if child in visiting:
                            cycles.append((child, node))
                        elif child not in visited:
                            stack.append((child, iter(child.children)))
                    except StopIteration:
                        visiting.remove(node)
                        visited.add(node)
                        stack.pop()
        return cycles

    def _build_type_specific_components(self):
        """构建按类型分类的点集和边集"""
        # 1. 按类型分类点集
        self.axon_points = [p for p in self.points if self.is_axon_render_type(p.type)]
        self.dendrite_points = [p for p in self.points if self.is_dendrite_type(p.type)]
        
        # 2. 按类型切分边集
        self.axon_edges = []
        self.dendrite_edges = []
        
        for edge in self.edges:
            if not edge.data:
                continue
                
            # 按类型切分边
            type_segments = self._split_edge_by_type(edge)
            
            for segment, segment_type in type_segments:
                if not segment:
                    continue
                
                # 创建新的边对象
                new_edge = Edge()
                new_edge.data = segment
                new_edge.neurite_type = segment_type
                new_edge.region_id = segment[-1].pixelvalue if segment else None
                new_edge._update_points_array()
                new_edge.getLength()
                
                if segment_type == "axon":
                    self.axon_edges.append(new_edge)
                elif segment_type == "dendrite":
                    self.dendrite_edges.append(new_edge)
    
    def _split_edge_by_type(self, edge):
        """按类型切分边，返回类型一致的连续段列表"""
        if not edge.data:
            return []
            
        segments = []
        current_segment = [edge.data[0]]
        current_role = self.classify_point_type(edge.data[0].type)
        
        for i in range(1, len(edge.data)):
            point = edge.data[i]
            point_role = self.classify_point_type(point.type)
            
            if point_role == current_role:
                # 类型相同，继续当前段
                current_segment.append(point)
            else:
                # 类型变化，结束当前段，开始新段
                if len(current_segment) > 1:  # 只保留有意义的段（至少2个点）
                    segments.append((current_segment, current_role))
                
                current_segment = [edge.data[i - 1], point]
                current_role = point_role
        
        # 添加最后一段
        if len(current_segment) > 1:
            segments.append((current_segment, current_role))
            
        return segments


if __name__ == "__main__":
    import os, sys
    if hasattr(sys.modules[__name__], '__file__'):
        _file_name = __file__
    else:
        _file_name = inspect.getfile(inspect.currentframe())
    CURRENT_FILE_PATH = os.path.dirname(_file_name)
    print(CURRENT_FILE_PATH)
    tree = NeuronTree()
    tree.readFile(r"../../resource/swcdata/RE/211975_029.swc")  
    
    if tree.edges:
        print(tree.edges[0].data[0].xyz if tree.edges[0].data else "No data in edge")
    else:
        print("No edges found")
