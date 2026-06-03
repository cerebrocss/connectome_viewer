"""
Atlas and Region Hierarchy Module

This module provides classes and functions for handling brain atlases, 
region hierarchies, and custom groupings.

- `AreaHierarchy`: A data class containing hardcoded dictionaries that define
  custom, semantically-grouped brain region hierarchies.
- `BrainRegion`: Represents a node in the brain region hierarchy, loaded from
  the official Allen Brain Atlas JSON file. It can load 3D annotation
  data and perform spatial queries.
- `RegionInfo`: A subclass of BrainRegion for handling additional info.
- `merge_area`: A function to map a detailed region from the official
  hierarchy to a custom, higher-level area defined in `AreaHierarchy`.
"""

import json
import os
import copy
import inspect
import sys
import nrrd
import numpy as np

# Determine the current file path regardless of execution context
if hasattr(sys.modules[__name__], '__file__'):
    _file_name = __file__
else:
    _file_name = inspect.getfile(inspect.currentframe())
CURRENT_FILE_PATH = os.path.dirname(os.path.abspath(_file_name))
# This file lives in repo/src/neuronvis/utils, so the repo root is 3 levels up.
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_FILE_PATH, "../../../"))

# When one module in a package needs to import a sibling module,
# the correct way is to use a relative import.
# The previous try-except block was causing issues and is not necessary
# now that the project structure is clean.


DEFAULT_ONTOLOGY_ENV_VAR = "NEURONVIS_ONTOLOGY_PATH"
DEFAULT_ANNOTATION_ENV_VAR = "NEURONVIS_ATLAS_PATH"


def _project_data_path(*parts):
    """Build an absolute path inside the project data directory."""
    return os.path.join(PROJECT_ROOT, *parts)


def _resolve_path_with_fallback(explicit_path, env_var_name, candidate_paths):
    """
    Resolve a file path from explicit value, environment variable, then fallbacks.

    The first existing path wins. Missing explicit or env paths do not stop the
    fallback chain, which keeps local development and cross-machine use simple.
    """
    candidates = []

    if explicit_path:
        candidates.append(os.path.abspath(os.path.expanduser(str(explicit_path))))

    env_path = os.environ.get(env_var_name)
    if env_path:
        candidates.append(os.path.abspath(os.path.expanduser(env_path)))

    for candidate in candidate_paths:
        candidates.append(os.path.abspath(candidate))

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    searched = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"Could not find a usable file for {env_var_name}. Searched:\n{searched}"
    )


def resolve_ontology_path(ontology_path=None):
    """Resolve the ontology file path with the project fallback order."""
    return _resolve_path_with_fallback(
        explicit_path=ontology_path,
        env_var_name=DEFAULT_ONTOLOGY_ENV_VAR,
        candidate_paths=[
            _project_data_path("data", "local", "misc", "1.json"),
            _project_data_path("data", "local", "misc", "info_css", "1.json"),
            _project_data_path("data", "local", "misc", "annot.txt"),
        ],
    )


def resolve_annotation_path(annotation_path=None):
    """Resolve the annotation volume path with the project fallback order."""
    return _resolve_path_with_fallback(
        explicit_path=annotation_path,
        env_var_name=DEFAULT_ANNOTATION_ENV_VAR,
        candidate_paths=[
            _project_data_path("data", "local", "misc", "annotation_10.nrrd"),
            _project_data_path("data", "local", "misc", "annotation_10_2017.nrrd"),
            _project_data_path("data", "local", "misc", "annotation_10_cache.pkl"),
            _project_data_path("data", "local", "misc", "annotation_10_2017_cache.pkl"),
        ],
    )


def _assign_structure_levels(region_json, level=0):
    """Assign depth values to an annot-derived region tree."""
    region_json["st_level"] = level
    for child in region_json.get("children", []):
        _assign_structure_levels(child, level + 1)


def _load_regions_from_annot(annot_path):
    """
    Build a minimal ontology tree from `annot.txt`.

    The file format is expected to be `id:parent_id:acronym`, where the root
    may have an empty parent field such as `997::root`.
    """
    region_map = {}
    order = []

    with open(annot_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split(":", 2)
            if len(parts) != 3:
                continue

            region_id_text, parent_id_text, acronym = parts
            region_id = int(region_id_text)
            parent_id = int(parent_id_text) if parent_id_text else None

            region_map[region_id] = {
                "id": region_id,
                "parent_structure_id": parent_id,
                "acronym": acronym.strip(),
                "children": [],
                "st_level": 0,
            }
            order.append(region_id)

    if not region_map:
        raise ValueError(f"annot.txt is empty or invalid: {annot_path}")

    roots = []
    for region_id in order:
        region_json = region_map[region_id]
        parent_id = region_json["parent_structure_id"]
        if parent_id in region_map:
            region_map[parent_id]["children"].append(region_json)
        else:
            roots.append(region_json)

    root_region = roots[0]
    _assign_structure_levels(root_region, level=0)
    return [root_region]


class AreaHierarchy:
    def __init__(self):
        self.balists_ENTlm={
        'LEC':["ENTl1","ENTl2","ENTl2a","ENTl2b","ENTl2/3","ENTl3","ENTl4","ENTl4/5","ENTl5","ENTl5/6","ENTl6a","ENTl6b"],
        "MEC":["ENTm1","ENTm2","ENTm2a","ENTm2b","ENTm3","ENTm4","ENTm5","ENTm5/6","ENTm6"]
        }

        self.balists_ENTOrigin={
        'ENT':["ENT"]
        }

        self.balists_ENT={
        'LEC1':["ENTl1"],
        "LEC2":["ENTl2","ENTl2a","ENTl2b"],
        'LEC2/3':["ENTl2/3"],
        "LEC3":["ENTl3"],
        "LEC4":["ENTl4"],
        "LEC4/5":["ENTl4/5"],
        "LEC5":["ENTl5"],
        "LEC5/6":["ENTl5/6"],
        "LEC6":["ENTl6a","ENTl6b"],
        "MEC1":["ENTm1"],
        "MEC2":["ENTm2","ENTm2a","ENTm2b"],
        "MEC3":["ENTm3"],
        "MEC4":["ENTm4"],
        "MEC5":["ENTm5"],
        "MEC5/6":["ENTm5/6"],
        "MEC6":["ENTm6"]

        }
        self.balists_ENTlayers={
            'layer1':["ENTl1","ENTm1"],
            'layer2':["ENTl2","ENTl2a","ENTl2b","ENTm2","ENTm2a","ENTm2b"],
            'layer2/3':["ENTl2/3"],
            'layer3':["ENTl3","ENTm3"],
            'layer4':["ENTl4","ENTm4"],
            'layer4/5':["ENTl4/5",],
            'layer5':["ENTl5","ENTm5"],
            'layer5/6':["ENTl5/6","ENTm5/6"],
            'layer6':["ENTl6a","ENTl6b","ENTm6"]
        }


        self.overall_ABBA={
        "Thalamus":["PVT","RE","AD","AV","AM","SMT","LD","LH"],
        #"Thalamus":["TH"],
        "Olfactory areas":["COA","PAA","TR","PIR"],
        #"Olfactory areas":["OLF"],
        "Isocortex":["ORB","MO","SS","AI","RSP","ACA","VISC","TEa","VIS","AUD"],
        "Hypothalamus":["DMH","VMH","PVp","LPO","MPO","TU","PH"],
        "Hippocampal formation":["lENT","mENT","SUB","ProS","PAR","PRE","POST","DG","CA1","CA2","CA3"],
        "Striatum":["CP","OT","LS","MEA","CEA","AAA","LSX"],
        #"Striatum":["STR"],
        "Cortical subplate":["PA","LA","BLA","BMA"],
        "Pallidum":["GPi","GPe","MS","NDB"],
        "Midbrain":["MRN"],
        #"Midbrain":["MB"],
        "Hindbrain":["CS"]
        }

        self.Isocortex={
        "ILA":['ILA'],
        "PL":['PL'],
        "ACA":['ACA'],
        "FRP":['FRP'],
        "ORB":["ORB"],
        "AI":["AI"],
        "RSP":["RSP"],
        "PERI":["PERI"],
        "ECT":["ECT"], # 外嗅
        "TEa":["TEa"],
        "AUD":['AUD'],
        'VIS':['VIS'],
        "MO":['MO1','MO2/3','MO5','MO6a','MO6b','MOp'],
        "MOs":["MOs"],
        "SS":["SS"],
        "GU":["GU"],
        "VISC":["VISC"],
        "AI":["AI"],
        "PTLp":["PTLp"]
        }

        self.Isocortex1={
        "ILA":['ILA'],
        "PL":['PL'],
        "ACA":['ACA'],
        "FRP":['FRP'],
        "ORB":["ORB"],
        "AI":["AI"],
        "RSP":["RSP"],
        "TEa":["TEa"],
        "AUD":['AUD'],
        'VIS':['VIS'],
        "MO":['MO1','MO2/3','MO5','MO6a','MO6b','MOp'],
        "MOs":["MOs"],
        "SS":["SS"],
        "GU":["GU"],
        "VISC":["VISC"],
        "AI":["AI"],
        "PTLp":["PTLp"],
        "PERI_ECT":["ECT","PERI"]
        }


        self.OLF={
        'AON': ['AON'] ,
        'TT': ['TT'] ,
        'MOB': ['MOB'] ,
        'DP': ['DP'] ,
        'COA': ['COA'] ,
        'TR': ['TR'] ,
        'PIR': ['PIR'] ,
        'PAA': ['PAA'] ,
        'AOB':['AOB'] ,
        'NLOT': ['NLOT'] ,
        }

        self.HIP={
        "CA1":["CA1"],
        "CA2":["CA2"],
        "CA3":["CA3"],
        "DG":["DG"],
        "SUB":["SUB"],
        "PAR":["PAR"],
        "POST":['POST'],
        "PRE":['PRE'],
        "ProS":["ProS"],
        "HATA":['HATA'],
        "APr":['APr'],
        }
        
        self.HIP1={
        "CA1":["CA1"],
        "CA2":["CA2"],
        "CA3":["CA3"],
        "DG":["DG"],
        "SUB":["SUB"],
        "SUBr":["PAR","POST","PRE","HATA","APr"],
        "ProS":["ProS"]
        }

        self.HIP2={
        "CA1":["CA1"],
        "CA2":["CA2"],
        "CA3":["CA3"],
        "DG":["DG"],
        "SUB":["SUB"],
        "SUBr":["PAR","POST","PRE","HATA","APr","ProS"],
        }

        self.CA={
        "CA1":["CA1"],
        "CA2":["CA2"],
        "CA3":["CA3"],
        }

        self.ENT={
        "ENTl":['ENTl'],
        "ENTm":['ENTm']
        }

        self.CTXsp={
        "6b":['6b'],
        "CLA":["CLA"],
        "EP":["EP"],
        "LA":['LA'],
        "BLA":['BLA'],
        "BMA":["BMA"],
        "PA":['PA']
        }

        self.STR={
        "STRd":['STRd'],
        "STRv":["STRv"],
        "LSX":["LSX"],
        "sAMY":['sAMY']
        }

        self.PAL={
        "PALd":['PALd'],
        "PALv":["PALv"],
        "PALm":["PALm"],
        "PALc":['PALc']
        }

        self.TH={
        "DORsm":['DORsm'],
        "DORpm":["DORpm"]
        }

        self.HY={
        "MEZ":["MEZ"],
        "LZ":["LZ"],
        "ME":["ME"],
        "PVZ":["PVZ"],
        "PVR":["PVR"]
        }

        self.MB={
        "MBsen":['MBsen'],
        "MBmot":["MBmot"],
        "MBsta":["MBsta"]
        }

        self.HB={
        "P":['P'],
        "MY":["MY"]
        }

        self.CB={
        "CBX":['CBX'],
        "CBN":["CBN"]
        }

        self.superArea={
        "Isocortex":["Isocortex"],
        "OLF":["OLF"],
        "TH":["TH"],
        "HY":["HY"],
        "HPF":["HIP","PAR","POST","PRE","SUB","ProS","HATA","APr"],
        "STR":["STR"],
        "PAL":["PAL"],
        "CTXsp":["CTXsp"],
        "BS":["HB","MB"],
        "CB":["CB"]
        }
        self.superArea2={
            "Isocortex":["Isocortex"],
            "OLF":["OLF"],
            "TH":["TH"],
            "HY":["HY"],
            "HPF":["HIP"],
            "STR":["STR"],
            "PAL":["PAL"],
            "CTXsp":["CTXsp"],
            "BS":["HB","MB"],
            "CB":["CB"]
        }
        self.CTX={
        "Isocortex":["Isocortex"],
        "OLF":["OLF"],
        "HPF":["HIP"]
        }
        
        self.subArea = {
            **self.Isocortex,
            **self.OLF,
            **self.HIP,
            **self.STR,
            **self.PAL,
            **self.TH,
            **self.HY,
            **self.MB,
            **self.HB,
            **self.CB,
            **self.CTXsp,
            **self.ENT
        }

    @classmethod
    def from_json_file(cls, json_path):
        """从JSON文件加载脑区层次结构"""
        instance = cls()
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # 将加载的字典设置为实例的属性
        for key, value in data.items():
            setattr(instance, key, value)
            
        return instance

    def get_all_children_ids(self, region_acronym, brain_region_instance):
        """获取给定区域的所有子区域ID"""
        all_children_ids = set()
        
        # 查找包含该区域的层次结构
        for key, hierarchy in self.__dict__.items():
            if region_acronym in hierarchy:
                # 获取该区域下的所有子区域
                sub_regions = hierarchy[region_acronym]
                for sub_region in sub_regions:
                    # 使用BrainRegion实例获取每个子区域的ID
                    region_id = brain_region_instance.getRegionIDFname(sub_region)
                    if region_id:
                        all_children_ids.add(region_id)
        
        return list(all_children_ids)

    def get_region_by_name(self, region_name):
        """根据区域名称查找区域信息"""
        for hierarchy in self.__dict__.values():
            if isinstance(hierarchy, dict):
                if region_name in hierarchy:
                    # 返回一个模拟的region对象，至少包含ID
                    # 注意：这里的实现可能需要根据实际需求进行调整
                    return {"name": region_name, "id": hash(region_name)}
        return None


class BrainRegion:
	"""
	Class representing a brain region with hierarchical structure.
	
	This class loads and manages brain region data, including parent-child relationships,
	3D annotations, and region properties. It provides methods for querying and 
	manipulating brain region data.
	"""
	
	# Default Z-coordinate for the middle of the brain
	mid_z = 570
	
	def __init__(self, auto_parse=True, ontology_path=None):
		"""Initialize a brain region object with default values.
		
		Args:
			auto_parse (bool): Whether to automatically parse JSON data.
				True for root regions, False for child regions to avoid recursion.
		"""
		# Data storage
		self.json = None          # Raw JSON data
		self.jsonobj = None       # JSON object for this region
		self.readdata = None      # 3D volume data for this region
		self.header = None        # Header information for NRRD data
		
		# Region properties
		self.ID = ''              # Unique identifier for this region
		self.name = ''            # Region name/acronym
		self.parentID = ''        # ID of parent region
		self.info = 0             # Numerical information/property value
		self.resulation = 10      # Resolution in microns (spelling maintained for compatibility)
		self.st_level = None      # Structure level in hierarchy
		
		# Hierarchical relationships
		self.children = []        # List of child BrainRegion objects
		self.childrenID = []      # List of child region IDs
		self.childrenjson = None  # JSON data for children
		self.ontology_path = ontology_path
		self.ontology_format = None

		if auto_parse:
			self.parseJson()

	def _load_root_region_json(self):
		"""Load the root region record from the configured ontology source."""
		self.ontology_path = resolve_ontology_path(self.ontology_path)
		extension = os.path.splitext(self.ontology_path)[1].lower()
		self.ontology_format = extension

		if extension == ".txt":
			self.json = _load_regions_from_annot(self.ontology_path)
		else:
			with open(self.ontology_path, "r", encoding="utf-8") as jsonfile:
				payload = json.load(jsonfile)

			if isinstance(payload, dict) and "msg" in payload:
				self.json = payload["msg"]
			elif isinstance(payload, list):
				self.json = payload
			else:
				raise ValueError(f"Unsupported ontology format in {self.ontology_path}")

		if not self.json:
			raise ValueError(f"Ontology file is empty: {self.ontology_path}")

		return self.json[0]

	def _apply_region_json(self, jsonobj):
		"""Fill the current node from a region JSON-like dictionary."""
		self.jsonobj = jsonobj
		self.ID = jsonobj["id"]
		self.parentID = jsonobj.get("parent_structure_id")
		self.name = jsonobj.get("acronym", "")
		if self.name == "fiber tracts":
			self.name = "fibertracts"
		self.childrenjson = list(jsonobj.get("children", []))
		self.st_level = jsonobj.get("st_level")

	def parseJson(self, jsonobj=None):
		"""
		Parse JSON data to load brain region information.
		
		Args:
			jsonobj (dict, optional): JSON object containing region data.
				If None, loads from the default JSON file.
		"""
		if jsonobj is None:
			jsonobj = self._load_root_region_json()

		self._apply_region_json(jsonobj)

		self.parse(self.childrenjson)
		
	# Alias for backward compatibility (maintaining old spelling)
	praseJson = parseJson
	
	def parse(self, json=None):
		"""
		Parse child regions from JSON data and create BrainRegion objects.
		
		Args:
			json (list, optional): List of JSON objects for child regions.
		"""
		self.children = []
		self.childrenID = []
		self.childrenjson = list(self.childrenjson if json is None else json or [])

		# Iterate through each child in the JSON data
		for child in self.childrenjson:
			# Create a new BrainRegion for each child (without auto-parsing to avoid recursion)
			br = BrainRegion(auto_parse=False, ontology_path=self.ontology_path)
			br.ontology_format = self.ontology_format
			# Parse the child's JSON data recursively
			br.parseJson(child)
			# Add the child to this region's children list
			self.children.append(br)
			# Keep track of child IDs separately
			self.childrenID.append(br.ID)
			
		# Add an "unknown" region for unclassified areas
		# This ensures all brain areas are accounted for
		br = BrainRegion(auto_parse=False, ontology_path=self.ontology_path)
		br.ontology_format = self.ontology_format
		br.name = 'unknow'
		br.ID = 0
		br.parentID = self.ID
		br.children = []
		br.childrenID = []
		br.childrenjson = []
		br.st_level = self.st_level + 1 if self.st_level is not None else None
		self.children.append(br)
		
	def annotation(self):
		"""
		Load annotation data (3D mask) for this brain region.
		
		Uses data_io module to get the structure mask and loads the NRRD file.
		The 3D volume data is stored in self.readdata.
		"""
		from . import data_io

		iondata = data_io.IONData()
		
		# Only load data if it hasn't been loaded already
		if self.readdata is None:
			res = []
			# Choose resolution based on the region's setting
			if self.resulation == 10:
				# Get 10-micron resolution mask
				res = iondata.getStructureMask(self.ID)
			else:
				# Get 25-micron resolution mask
				res = iondata.getStructureMask25(self.ID)
				
			# If data retrieval was successful (res[0] is True)
			if res[0]:
				print("loading nrrd ... ")
				# Read NRRD file with Fortran-style indexing
				self.readdata, self.header = nrrd.read(res[1], index_order='F')
				# Note: commented line would restrict to left hemisphere only
				# self.readdata = self.readdata[:,:,0:self.mid_z]
				print(f"loaded only left brain {res[1]}")

	def pointsIn(self, points):
		"""
		Find points that are inside this brain region.
		
		Args:
			points (list): List of point objects with x, y, z coordinates.
			
		Returns:
			list: List of points that are inside the region.
		"""
		pointsin = []
		# Ensure annotation data is loaded
		self.annotation()
		
		# Check each point to see if it's inside the region
		for point in points:
			# Calculate z-coordinate, handling mirroring for right hemisphere
			# If point is in left hemisphere, use directly; otherwise mirror
			z = int(point.z/10) if self.mid_z > int(point.z/10) else self.mid_z*2-1-int(point.z/10)
			
			# Check if the point is in the region (non-zero value in readdata)
			if self.readdata[int(point.x/10), int(point.y/10), z]:
				pointsin.append(point)
				
		return pointsin

	def getRegion(self, name=None, id=None):
		"""
		Find a brain region by name or ID using recursive search.
		
		Args:
			name (str, optional): Region name to search for.
			id (int/str, optional): Region ID to search for.
			
		Returns:
			BrainRegion: The found region or None if not found.
		"""
		if name is not None:
			# Search by name
			res = None
			# Check if this region matches
			if self.name == name:
				res = self
			else:
				# Recursively search through children
				for child in self.children:
					res = child.getRegion(name)
					# Return as soon as a match is found
					if res:
						break
			return res
			
		elif id is not None:
			# Search by ID
			res = None
			# Check if this region matches
			if self.ID == id:
				res = self
			else:
				# Recursively search through children
				for child in self.children:
					res = child.getRegion(name=None, id=id)
					# Return as soon as a match is found
					if res:
						break
			return res
	
	def getRegionFid(self, id=997):
		"""
		Get region by ID (alternative implementation).
		
		Args:
			id (int): Region ID to search for.
			
		Returns:
			BrainRegion: The found region or None if not found.
		"""
		res = None
		# Check if this region matches the ID
		if self.ID == int(id):
			res = self
		else:
			# Recursively search through children
			for child in self.children:
				res = child.getRegionFid(int(id))
				# Return as soon as a match is found
				if res:
					break
		return res
	
	def getRegionnameFID(self, id=997):
		"""
		Get region name by ID.
		
		Args:
			id (int): Region ID to search for.
   
		Returns:
			str: Name of the region with the specified ID.
		"""
		# Find the region by ID and return its name
		if self.getRegion(id=id) is None:
			return None
		else:
			return self.getRegion(id=id).name

	def getRegionIDFname(self, name='root'):
		"""
		Get region ID by name.
		
		Args:
			name (str): Region name to search for.
			
		Returns:
			int: ID of the region with the specified name.
		"""
		# Find the region by name and return its ID
		if self.getRegion(name) is None:
			return None
		else:
			return self.getRegion(name).ID

	def getList(self, res):
		"""
		Recursively build a list of all child regions.
		
		Args:
			res (list): The list to append child regions to.
		"""
		# Add this region to the list
		res.append(self)
		# Recursively add all children
		for child in self.children:
			child.getList(res)

	def getChildList(self, res, result='id'):
		"""
		Get a list of all child IDs or names.
		
		Args:
			res (list): The list to append results to.
			result (str): 'id' or 'name' to specify what to return.
		"""
		childlist = []
		self.getList(childlist)
		# Remove the parent itself from the list
		if self in childlist:
			childlist.remove(self)
		# Extract the desired attribute (ID or name)
		if result == 'id':
			for i in childlist:
				res.append(i.ID)
		elif result == 'name':
			for i in childlist:
				res.append(i.name)

	def getFatherList(self, name='root', namelist=False, idlist=False):
		"""
		Get the list of parent regions up to the root.
		
		Args:
			name (str): The name of the starting region.
			namelist (bool): If True, returns a list of names.
			idlist (bool): If True, returns a list of IDs.
			
		Returns:
			list: List of parent regions, names, or IDs.
		"""
		if namelist and idlist:
			# Return object list if both are True
			return self.getFatherList(name)
			
		# Find the starting region
		region = self.getRegion(name)
		if region is None:
			return []
			
		res = [region]
		# Traverse up the hierarchy until the root is reached
		while region.parentID:
			region = self.getRegion(id=region.parentID)
			if region:
				res.append(region)
			else:
				break
				
		if namelist:
			# Return list of names
			return [i.name for i in res]
		elif idlist:
			# Return list of IDs
			return [i.ID for i in res]
			
		return res

	def getRegionChildList(self, name='root'):
		"""
		Get the list of direct children for a given region.
		
		Args:
			name (str): The name of the region.
			
		Returns:
			list: A list of BrainRegion objects for the direct children.
		"""
		# Find the region by name
		res = self.getRegion(name)
		if res is None:
			return []
		return res.children

	def getRegionList(self, name=None, id=None):
		"""
		Get a list of all regions in the hierarchy.
		
		Args:
			name (str, optional): Not used.
			id (int/str, optional): Not used.
			
		Returns:
			list: A list of all BrainRegion objects.
		"""
		res = []
		# Start recursion from this region
		self.getList(res)
		return res

	def getPropertyList(self, res):
		"""
		Recursively build a list of properties from all child regions.
		
		This method seems to collect the 'info' attribute from each region.
		
		Args:
			res (list): The list to append info values to.
		"""
		# Add this region's info to the list
		res.append(self.info)
		# Recursively add info from all children
		for child in self.children:
			child.getPropertyList(res)

	def getRegionPropertyList(self, name='root'):
		"""
		Get a list of 'info' properties for a region and its children.
		
		Args:
			name (str): The name of the starting region.
			
		Returns:
			list: A list of 'info' values.
		"""
		res = []
		# Find the starting region by name
		region = self.getRegion(name)
		if region is None:
			return res
			
		# Get the property list for the found region and its descendants
		region.getPropertyList(res)
		return res

	def getSumProperty(self, name='root'):
		"""
		Calculate the sum of the 'info' property for a region and its descendants.
		
		Args:
			name (str): The name of the starting region.
			
		Returns:
			int/float: The sum of 'info' properties.
		"""
		# Get the list of properties
		res = self.getRegionPropertyList(name)
		# Return the sum of the list
		return sum(res)

	def is_ancestor(self, parent_id, child_id):
		"""Checks if a region (parent_id) is an ancestor of another region (child_id)."""
		if parent_id == child_id:
			return True
		
		parent_region = self.getRegionFid(id=parent_id)
		if not parent_region:
			return False
			
		children_list = []
		parent_region.getChildList(children_list, result='id')
		
		return child_id in children_list

	def merge(self, other_region):
		"""
		Merge another brain region's data into this one.
		
		Args:
			other_region (BrainRegion): The region to merge from.
		"""
		# Extend children and childrenID lists
		self.children.extend(other_region.children)
		self.childrenID.extend(other_region.childrenID)
		# Concatenate JSON data for children
		self.childrenjson = list(self.childrenjson or [])
		self.childrenjson.extend(list(other_region.childrenjson or []))

	def print(self):
		"""Print the name and ID of this region and all its descendants."""
		# Print current region's info
		print(self.name, self.ID)
		# Recursively print for all children
		for child in self.children:
			child.print()

	def __str__(self):
		"""Return a string representation of the brain region."""
		# Format as "name (ID)"
		return f"{self.name}({self.ID})"


class RegionInfo(BrainRegion):
	"""
	A subclass of BrainRegion to associate additional information.
	
	This class extends BrainRegion to handle and set informational
	attributes, likely for analysis or visualization purposes.
	"""
	
	def __init__(self, region=None):
		"""
		Initialize a RegionInfo object.
		
		Args:
			region (BrainRegion, optional): An existing BrainRegion to copy from.
		"""
		super().__init__()
		if region:
			# Copy attributes from the provided region
			self.__dict__ = copy.deepcopy(region.__dict__)

	def setInfo(self, infomations):
		"""
		Set the 'info' attribute for this region and its descendants.
		
		Args:
			infomations (dict): A dictionary mapping region names to info values.
		"""
		# Check if this region's name is in the dictionary
		if self.name in infomations:
			# Set the info value
			self.info = infomations[self.name]
			
		# Recursively set info for all children
		for child in self.children:
			# Ensure child is a RegionInfo object before calling setInfo
			if not isinstance(child, RegionInfo):
				# This part of the logic seems complex and might need review.
				# It appears to be trying to "upgrade" BrainRegion objects to RegionInfo
				# objects in place, which can be tricky.
				idx = self.children.index(child)
				self.children.remove(child)
				node = RegionInfo(child)
				self.children.insert(idx, node)
				node.setInfo(infomations)
			else:
				child.setInfo(infomations)

	def setInfoID(self, infomations):
		"""
		Set the 'info' attribute based on region ID.
		
		Args:
			infomations (dict): A dictionary mapping region IDs to info values.
		"""
		# Check if this region's ID is in the dictionary
		if self.ID in infomations:
			# Set the info value
			self.info = infomations[self.ID]
			
		# Recursively set info for all children
		for child in self.children:
			child.setInfoID(infomations)


def merge_area(brain_region_instance, area_name, custom_hierarchy_dict):
    """
    Finds the custom 'super-area' for a given brain region name.

    This function takes a specific brain area, finds all its parents in the
    official hierarchy, and then checks if any of those parents match the
    user-defined areas in the custom hierarchy dictionary.

    Args:
        brain_region_instance (BrainRegion): An instantiated and loaded BrainRegion object.
        area_name (str): The name of the specific brain area (e.g., 'DG').
        custom_hierarchy_dict (dict): A dictionary from an AreaHierarchy instance
                                      (e.g., AreaHierarchy().superArea).

    Returns:
        str: The name of the super-area, or None if no mapping is found.
    """
    if area_name == 'unknow':
        return None
    
    # Use the provided brain region instance to get the list of parent regions
    father_list_obj = brain_region_instance.getFatherList(area_name)
    if not father_list_obj:
        return None
        
    father_list = [i.name for i in father_list_obj]
    father_set = set(father_list)
    
    # Iterate through the custom hierarchy to find a matching super-area
    for superarea, defined_fathers in custom_hierarchy_dict.items():
        if father_set.intersection(defined_fathers):
            return superarea
            
    return None
