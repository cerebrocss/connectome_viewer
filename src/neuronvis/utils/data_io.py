import requests
import os
import json
import time
from pathlib import Path
import codecs
import pandas as pd
import inspect

# CORRECTED: The import of swc_loader is removed from the top level to break the circular dependency.
# It will be imported locally inside the functions that need it.
# from ..core.swc_loader import NeuronTree 
from ..utils import atlas

# --- Helper function to get project root ---
def get_project_root() -> Path:
    """Returns project root folder by navigating up from the current file."""
    return Path(__file__).resolve().parent.parent.parent.parent

class IONData:
    def __init__(self, ip='10.10.48.110'):
        self.ip = ip
        # Use a robust method to define the resource path
        self.localResourcePath = get_project_root() / "resource"
        self.savepath = self.localResourcePath # For consistency

    def getSoma(self,sampleid):
        url='http://'+self.ip+'/neuronbrowser/api/user/getSoma?fMOST_id='+str(sampleid)
        res=requests.get(url) #返回一个消息实体
        while res.status_code!=200:
            print("try again")
            time.sleep(1)
            res=requests.get(url) 
        return  json.loads(res.text)

    def getSampleInfo(self,fMOSTID=None,projectID=''):
        if fMOSTID==None and projectID!='':
            url='http://'+self.ip+'/neuronbrowser/api/user/getSampleInfo?project_id='+projectID
        else:
            url='http://'+self.ip+'/neuronbrowser/api/user/getSampleInfo?project_id='+projectID+'&fMOST_id='+fMOSTID

        res=requests.get(url) #返回一个消息实体
        while res.status_code!=200:
            print("try again")
            time.sleep(1)
            res=requests.get(url) 
        return  json.loads(res.text)

    def getNeuronListByProjectRegion(self,regionName):
        url='http://'+self.ip+'/neuronbrowser/api/user/projectRegion?region='+regionName
        res=requests.get(url) #返回一个消息实体
        while res.status_code!=200:
            print("try again")
            time.sleep(1)
            res=requests.get(url) 
        return  json.loads(res.text)

    def getNeuronListByTerminalRegion(self,regionName):
        url='http://'+self.ip+'/neuronbrowser/api/user/terminalRegion?region='+regionName
        res=requests.get(url) #返回一个消息实体
        while res.status_code!=200:
            print("try again")
            time.sleep(1)
            res=requests.get(url) 
        return  json.loads(res.text)


#       fuzzy search
    def getNeuronListBySomaRegion(self,regionName,fuzzy=True): # fuzzy=True 模糊搜索
        url='http://'+self.ip+'/neuronbrowser/api/user/neuronsBySoma?region='+regionName
        res=requests.get(url) #返回一个消息实体
        while res.status_code!=200:
            print("try again")
            time.sleep(1)
            res=requests.get(url) 
        if fuzzy:
            return  json.loads(res.text)
        else:
            ns= json.loads(res.text)
            neurons=[]
            for neuron in ns:
                if neuron['region']==regionName:
                    neurons.append(neuron)
            return neurons

    def getNeuronListBySomaBrainRegion(self, regionName, brain_region_instance):
        """Finds neurons by soma location within a large brain region (including sub-regions)."""
        sub_region_list = brain_region_instance.getRegionList(name=regionName)
        neurons = []
        for subregion in sub_region_list:
            # Assuming getRegionList returns objects with a 'name' attribute
            ns = self.getNeuronListBySomaRegion(subregion.name, fuzzy=False)
            if ns:
                neurons.extend(ns)
        return neurons

    def getNeuronListByProjectBrainRegion(self, regionName, brain_region_instance):
        """Finds neurons that project to a large brain region (including sub-regions)."""
        sub_region_list = brain_region_instance.getRegionList(name=regionName)
        neurons = []
        for subregion in sub_region_list:
             # Assuming getRegionList returns objects with a 'name' attribute
            ns = self.getNeuronListByProjectRegion(subregion.name)
            if ns:
                neurons.extend(ns)
        
        # Deduplicate results
        df = pd.DataFrame(neurons)
        if df.empty:
            return []
        df2 = df.drop_duplicates()
        
        # Convert back to list of dicts
        return df2.to_dict('records')

    def getNeuronListBySampleID(self,sampleid):
        url='http://'+self.ip+'/neuronbrowser/api/user/selectNeurons?id='+sampleid
        res=requests.get(url) #返回一个消息实体
        while res.status_code!=200:
            print("try again")
            time.sleep(1)
            res=requests.get(url) 
        return  json.loads(res.text)

    def getNeuronPropertyByID(self, sampleid, neuronid):
        """Retrieve neuron property data and cache it locally."""
        # Build paths using pathlib to avoid type errors
        path = self.localResourcePath / "json" / sampleid
        file = path / f"{neuronid}.json"

        if file.exists():
            with open(file) as f:
                swccontext = f.read()
            return json.loads(swccontext)

        # Ensure the directory exists before downloading
        path.mkdir(parents=True, exist_ok=True)
        url = (
            "http://" + self.ip +
            "/neuronbrowser/api/user/neuronProperty?sampleid=" +
            sampleid + "&&neuronid=" + neuronid
        )
        res = requests.get(url)
        if res.status_code != 200:
            print('requests :', res.status_code, url, 'try again')
            time.sleep(0.2)
            return self.getNeuronPropertyByID(sampleid, neuronid)

        with open(file, 'w+') as f:
            print('write ', file)
            swccontext = res.text[1:-1]
            swccontext = codecs.decode(swccontext, 'unicode_escape')
            f.write(swccontext)
        return json.loads(swccontext)

    def getPropertiesDF(self, neurons, savetocsv=False, batch_size=100, parallel=True):
        # 并行处理获取属性
        if parallel:
            from concurrent.futures import ThreadPoolExecutor
            
            def get_neuron_property(neuron):
                return (neuron['sampleid']+'-'+neuron['name'], 
                        self.getNeuronPropertyByID(neuron['sampleid'], neuron['name']))
            
            # 分批处理，避免创建过多线程
            propertyJson = {}
            for i in range(0, len(neurons), batch_size):
                batch = neurons[i:i+batch_size]
                with ThreadPoolExecutor(max_workers=min(10, len(batch))) as executor:
                    results = executor.map(get_neuron_property, batch)
                    for key, value in results:
                        propertyJson[key] = value
        else:
            # 原始的串行处理
            propertyJson = {}
            for neuron in neurons:
                key = neuron['sampleid'] + '-' + neuron['name']
                propertyJson[key] = self.getNeuronPropertyByID(neuron['sampleid'], neuron['name'])
        # 修改DataFrame构建方式
        # 首先收集所有可能的索引/属性名
        all_properties = {}
        columns = []##储存神经元ID
        
        # 第一遍：收集所有属性名和神经元列表
        for neuron, property in propertyJson.items():
            columns.append(neuron)
            items = property.items()
            
            for key, value in items:
                if type(value) == dict:
                    for subkey, subvalue in value.items():
                        all_properties[str(key)+"."+str(subkey)] = None
                elif type(value) == list:
                    for i in value:
                        all_properties[str(key)+"."+str(value.index(i))] = None
                elif str(key) != 'somaregion':
                    all_properties[str(key)] = None
        
        # 第二遍：构建数据矩阵
        data_matrix = []
        index_list = sorted(all_properties.keys())
        
        # 对每个神经元，创建一个完整的属性向量
        for neuron, property in propertyJson.items():
            neuron_data = {k: 0 for k in index_list}  # 默认值为0
            items = property.items()
            
            for key, value in items:
                if type(value) == dict:
                    for subkey, subvalue in value.items():
                        prop_key = str(key)+"."+str(subkey)
                        if prop_key in neuron_data:
                            neuron_data[prop_key] = subvalue
                elif type(value) == list:
                    for i in value:
                        prop_key = str(key)+"."+str(value.index(i))
                        if prop_key in neuron_data:
                            neuron_data[prop_key] = str(i)
                elif str(key) != 'somaregion' and str(key) in neuron_data:
                    neuron_data[str(key)] = value
            
            # 按索引顺序添加数据
            data_matrix.append([neuron_data[k] for k in index_list])
        
        # 创建最终DataFrame
        projectmat = pd.DataFrame(data_matrix, columns=index_list)
        projectmat = projectmat.transpose()  # 转置，使属性作为行
        projectmat.columns = columns
        projectmat.index.name = 'property'
        projectmat = projectmat.reset_index()
        
        if savetocsv:
            projectmat.to_csv(self.savepath / "neuronProperty.csv", index=False)
        return projectmat
        # pass

    def getNeuronsBySampleID(self,sampleid):
        neuronlist = self.getNeuronListBySampleID(sampleid)
        neuronswc=[]
        for neuron in neuronlist:
            neuronswc.append(self.getNeuronByID(sampleid,neuron['name']))
        return neuronswc

    def getNeuronTreeBySampleID(self,sampleid):
        from ..core.swc_loader import NeuronTree # Local import to break cycle
        neuronlist = self.getNeuronListBySampleID(sampleid)
        neurontrees=[]
        for neuron in neuronlist:
            neurontrees.append(self.getNeuronTreeByID(sampleid,neuron['name']))
        return neurontrees

    def getNeuronByID(self,sampleid,neuronid):
        pathstr = self.localResourcePath / "swc" / sampleid # More specific folder
        file = pathstr / f"{neuronid}.swc"
        
        if file.exists():
            return file
        else:
            pathstr.mkdir(parents=True, exist_ok=True)
            url='http://'+self.ip+'/neuronbrowser/swc?sampleid='+sampleid+'&&neuronid='+neuronid
            try:
                res=requests.get(url, timeout=10)
                res.raise_for_status() # Raises an exception for bad status codes
                
                swc_context = res.text
                with open(file, 'w') as f:
                    f.write(swc_context)
                return swc_context
            except requests.exceptions.RequestException as e:
                print(f"Error downloading SWC for {sampleid}/{neuronid}: {e}")
                return None

    def getNeuronTreeByID(self,sampleid,neuronid):
        from ..core.swc_loader import NeuronTree # Local import to break cycle
        nt=NeuronTree()
        swcfile=self.getNeuronByID(sampleid,neuronid)
        nt.readFile(swcfile)
        return nt

    def getRawNeuronTreeByID(self,sampleid,neuronid):
        from ..core.swc_loader import NeuronTree # Local import to break cycle
        nt=NeuronTree()
        url='http://'+self.ip+'/neuronbrowser/swc?sampleid='+sampleid+'&&neuronid='+neuronid
        nt.readUrl(url)
        info = self.getSampleInfo(sampleid)
        url = 'http://10.10.31.31/swc/newswc/'+info[0]['project_id']+'/'+sampleid+'/swc_raw/'+neuronid
        filename = '../resource/swc_raw/'+sampleid+'/'+neuronid
        self.downloadfile(url,filename)
        tree = NeuronTree()
        tree.readFile(filename)
        return tree

    def downloadfile(self,url,filename=None):
        if(not filename):                         #如果参数没有指定文件名
            filename=os.path.basename(url)          #取用url的尾巴为文件名
        Path(os.path.dirname(filename)).mkdir(parents=True, exist_ok=True)
        leng=1
        while(leng==1):
            torrent=requests.get(url)
            leng=len(list(torrent.iter_content(1024)))  #下载区块数
            if(leng==1):                                #如果是1 就是空文件 重新下载
                print(filename,' download failed and will download again',url)
                time.sleep(1)
            else:
                pass
            print(filename,' downloaded')
        with open(filename,'wb') as f:                
            for chunk in torrent.iter_content(1024):    #防止文件过大，以1024为单位一段段写入
                f.write(chunk)
        

    def getAnnotation(self):
        return self.getFileFromServer('annotation.nrrd')

    def getFileFromServer(self,filename):
        url='http://'+self.ip+'/neuronbrowser/api/user/getFile?filename='+filename
        
        cache_path = self.localResourcePath / "cache/public"
        cache_path.mkdir(parents=True, exist_ok=True)
        file_path = cache_path / filename

        if file_path.exists():
            print(filename," exists")
            return str(file_path)
        else:
            return self.downloadfile(url, filename=file_path)

    def getStructureMask(self,id):
        url='http://'+self.ip+'/neuronbrowser/api/user/structureMask?id='+str(id)
        
        cache_path = self.localResourcePath / "cache/structure"
        cache_path.mkdir(parents=True, exist_ok=True)
        file_path = cache_path / f"{id}.nrrd"
        
        if file_path.exists():
            return True, str(file_path)
        else:
            try:
                res=requests.get(url, stream=True, timeout=30)
                res.raise_for_status()
                with open(file_path, 'wb') as f:
                    for chunk in res.iter_content(chunk_size=8192):
                        f.write(chunk)
                return True, str(file_path)
            except requests.exceptions.RequestException as e:
                print(f"Failed to download structure mask for ID {id}: {e}")
                return False, str(e)

    def getStructureMask25(self,id):
        url='http://'+self.ip+'/neuronbrowser/api/user/structureMask25?id='+str(id)

        cache_path = self.localResourcePath / "cache/structure25"
        cache_path.mkdir(parents=True, exist_ok=True)
        file_path = cache_path / f"{id}.nrrd"

        if file_path.exists():
            return True, str(file_path)
        else:
            try:
                res=requests.get(url, stream=True, timeout=30)
                res.raise_for_status()
                with open(file_path, 'wb') as f:
                    for chunk in res.iter_content(chunk_size=8192):
                        f.write(chunk)
                return True, str(file_path)
            except requests.exceptions.RequestException as e:
                print(f"Failed to download 25um structure mask for ID {id}: {e}")
                return False, str(e)

if __name__=="__main__":
    from scipy.cluster.hierarchy import linkage ,fcluster,fclusterdata,dendrogram
    from scipy import spatial

    import numpy as np
    from scipy.spatial import Delaunay
    import matplotlib.pyplot as plt

    iondata =IONData()
    # neuronlist=iondata.getNeuronListBySampleID('000002')
    # neuronlist=iondata.getNeuronListBySomaRegion('AI')
    info = iondata.getSampleInfo('221043')
    neuronlist=iondata.getNeuronListBySampleID('221043')
    iondata.getNeuronByID(neuronlist[0]['sampleid'],neuronlist[0]['name'])
    # print(AINeuronlist)
    # terminalPAGNeuronlist=iondata.getNeuronListByTerminalRegion('PAG')
    # projectPAGNeuronlist=iondata.getNeuronListByProjectRegion('SO')
    # print(projectPAGNeuronlist)


    # distance = spatial.distance.pdist(matData.astype(float))
    # linkresult = linkage(distance,method='average',metric='euclidean')
    # fcluster(linkresult,t=0.99,criterion='inconsistent',depth=2,R=None,monocrit=None)#这个需要先计算linkage，再出结果
    # print(linkresult)
    # dendrogram(linkresult,labels=prodf.columns[1:])
    # plt.xticks(fontsize=12,rotation = 30, ha = 'right')
    # plt.show()
    # # g= sns.clustermap(prodf)
    # swc = iondata.getNeuronByID('192106', '001.swc')
    # pro = iondata.getNeuronPropertyByID('192106', '001.swc')
    # iondata.getAnnotation()
    # loader = NeuronTree()
    # loader.readSWC(swc)
    # print(pro)
    pass