import numpy as np
from GUI.utils_visual import log


def add_new_bands(image_array , bands:[]):
    image_with_new_bands = image_array.copy()
    for band in bands: 
        image_with_new_bands = np.vstack([
        image_with_new_bands,
        band[np.newaxis, :, :]
        ])
    return  image_with_new_bands 


def preprocessing(base_image_array,logger=None):
    
    ndvi  = (base_image_array[7] - base_image_array[3]) / (base_image_array[7] + base_image_array[3])
    log("- NDVI calculated.", logger)

    sarvi = (1.5 * (base_image_array[7] - base_image_array[3])) / (base_image_array[7] + base_image_array[3] + 0.5)
    # plt.imshow(sarvi, cmap='RdYlGn')
    # plt.colorbar()
    # plt.title('SARVI')
    log("- SARVI calculated.", logger)
    
    # Enhanced Vegetation Index (abbrv. EVI) // General formula: 2.5 * (NIR - RED) / ((NIR + 6*RED - 7.5*BLUE) + 1)
    evi = 2.5 * (base_image_array[7] - base_image_array[3]) / (base_image_array[7] + 6 * base_image_array[3] - 7.5 * base_image_array[1] + 1)
    # plt.imshow(evi, cmap='RdYlGn')  
    # plt.colorbar()
    # plt.title('EVI')
    log("- EVI calculated.", logger)
    
    msavi = (2 * base_image_array[7] + 1 - np.sqrt((2 * base_image_array[7] + 1)**2 - 8 * (base_image_array[7] - base_image_array[3]))) / 2
    # plt.imshow(msavi, cmap='RdYlGn')
    # plt.colorbar()
    # plt.title('MSAVI')
    log("- MSAVI calculated.",  logger)
    gndvi = (base_image_array[7] - base_image_array[4]) / (base_image_array[7] + base_image_array[4])
    # plt.imshow(gndvi, cmap='RdYlGn')    
    # plt.colorbar()
    # plt.title('GNDVI')
    log("- GNDVI calculated.", logger)
    
    gci = (base_image_array[7] / base_image_array[2]) - 1
    # plt.imshow(gci, cmap='RdYlGn')
    # plt.colorbar()
    # plt.title('GCI') 
    log("- GCI calculated.", logger)

    npcri = (base_image_array[2] - base_image_array[3]) / (base_image_array[2] + base_image_array[3])
    # plt.imshow(npcri, cmap='RdYlGn')
    # plt.colorbar()
    # plt.title('NPCRI') 
    log("- NPCRI calculated.", logger)

    base_image_array_with_new_bands = add_new_bands(base_image_array, [ndvi,sarvi,gci,gndvi,msavi,evi,npcri])
    
    log("[LOG] Preprocessing completed.", logger)
    
    return base_image_array, base_image_array_with_new_bands
