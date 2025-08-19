
import os
import rasterio
from PIL import Image
import numpy as np
import os
import rasterio
import subprocess
from PIL import Image
from skimage.io import imread,imshow
import numpy as np
from timeit import default_timer as timer
from _snic.lib import SNIC_main
from cffi import FFI
from pathlib import Path
from PIL import Image


def segment(imgname, numsuperpixels, compactness, doRGBtoLAB):
	#--------------------------------------------------------------
	# read image and change image shape from (h,w,c) to (c,h,w)
	#--------------------------------------------------------------
	if isinstance(imgname, np.ndarray):
		img = imgname
	else:
		img = np.asarray(Image.open(imgname))
	print(img.shape)

	dims = img.shape
	h,w,c = dims[0],dims[1],1
	if len(dims) > 1:
		c = dims[2]
		img = img.transpose(2,0,1) # check this and change to np.transpose
		print(c, "channels")

	#-------------------------------------------------------------- 
	# Reshape image to a single dimensional vector
	#--------------------------------------------------------------
	img = img.reshape(-1).astype(np.double)
	labels = np.zeros((h,w), dtype = np.int32)
	numlabels = np.zeros(1,dtype = np.int32)
	#--------------------------------------------------------------
	# Prepare the pointers to pass to the C function
	#--------------------------------------------------------------
	ffibuilder = FFI()
	pinp = ffibuilder.cast("double*", ffibuilder.from_buffer(img))
	plabels = ffibuilder.cast("int*", ffibuilder.from_buffer(labels.reshape(-1)))
	pnumlabels = ffibuilder.cast("int*", ffibuilder.from_buffer(numlabels))

	
	start = timer()
	SNIC_main(pinp,w,h,c,numsuperpixels,compactness,doRGBtoLAB,plabels,pnumlabels)
	end = timer()

	#--------------------------------------------------------------
	# Collect labels
	#--------------------------------------------------------------
	print("number of superpixels: ", numlabels[0])
	print("time taken in seconds: ", end-start)

	return labels.reshape(h,w),numlabels[0]


def drawBoundaries(imgname,labels,numlabels):

	if isinstance(imgname, np.ndarray):
		img = imgname
	else:
		img = Image.open(imgname)	
		img = np.array(img)
	
	print(img.shape)

	ht,wd = labels.shape

	for y in range(1,ht-1):
		for x in range(1,wd-1):
			if labels[y,x-1] != labels[y,x+1] or labels[y-1,x] != labels[y+1,x]:
				img[y,x,:] = 0

	return img
	
# Before calling this function, please compile the C code using
# "python compile.py" on the command line

latest_labels = None
latest_imgname = None

def snicdemo(image_path:str, numsuperpixels:int = 500, compactness: float = 20.0, doRGBtoLAB: bool = False ):
	#--------------------------------------------------------------
	# Set parameters and call the C function
	#--------------------------------------------------------------
	#numsuperpixels = 500
	#compactness = 20.0
	#doRGBtoLAB = False # only works if it is a three channel image

	global latest_labels, latest_imgname

	with rasterio.open(image_path) as src:
		imgname = src.read()
		sar = src.read()
		sar = np.transpose(sar, (1, 2, 0))
		imgname = sar.astype(np.uint8)

	labels,numlabels = segment(imgname,numsuperpixels,compactness,doRGBtoLAB)
	print("Unique segment labels:", np.unique(labels))
	print("Total segments:", len(np.unique(labels)))
	#--------------------------------------------------------------
	# Display segmentation result
	#------------------------------------------------------------
	segimg = drawBoundaries(imgname,labels,numlabels)
	segimg_u8 = segimg.astype(np.uint8, copy=False)

	latest_labels = labels
	latest_imgname = imgname

	# Detect base path depending on environment
	if "__file__" in globals():
		base_path = Path(__file__).resolve().parent   # Running from script
	else:
   		base_path = Path(os.getcwd())  # Running from Jupyter/IPython
		   
	# Define static/masks folder
	static_path = base_path / "static"
	masks_path  = static_path/ "masks"
	masks_path.mkdir(parents=True, exist_ok=True)

	# Image.fromarray(segimg).show()
	output_filename = masks_path / "latest_snic.png" 
	try:
		Image.fromarray(segimg).save(output_filename)
	except Exception as e:
		raise RuntimeError("failed saving SNIC overlay to {output_filename}: {e}")
	
	print(f"[SNIC] saved overlay -> {output_filename}")

	#Save outputs before returning

	return labels, imgname

#snicdemo()



