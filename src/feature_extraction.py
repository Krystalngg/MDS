import pefile
import pandas as pd
import math
import numpy as np

def calculate_entropy(data):
    if not data:
        return 0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    probs = counts / len(data)
    entropy = -np.sum([p * math.log(p, 2) for p in probs if p > 0])
    return entropy

def extract_features(file_path):
    try:
        pe = pefile.PE(file_path)
    except Exception as e:
        print(f"[ERROR] Cannot parse PE file {file_path}: {e}")
        return pd.DataFrame()  # empty row nếu lỗi

    features = {
        'MajorLinkerVersion': getattr(pe.OPTIONAL_HEADER, "MajorLinkerVersion", 0),
        'MinorOperatingSystemVersion': getattr(pe.OPTIONAL_HEADER, "MinorOperatingSystemVersion", 0),
        'MajorSubsystemVersion': getattr(pe.OPTIONAL_HEADER, "MajorSubsystemVersion", 0),
        'SizeOfStackReserve': getattr(pe.OPTIONAL_HEADER, "SizeOfStackReserve", 0),
        'TimeDateStamp': getattr(pe.FILE_HEADER, "TimeDateStamp", 0),
        'MajorOperatingSystemVersion': getattr(pe.OPTIONAL_HEADER, "MajorOperatingSystemVersion", 0),
        'Characteristics': getattr(pe.FILE_HEADER, "Characteristics", 0),
        'ImageBase': getattr(pe.OPTIONAL_HEADER, "ImageBase", 0),
        'Subsystem': getattr(pe.OPTIONAL_HEADER, "Subsystem", 0),
        'MinorImageVersion': getattr(pe.OPTIONAL_HEADER, "MinorImageVersion", 0),
        'MinorSubsystemVersion': getattr(pe.OPTIONAL_HEADER, "MinorSubsystemVersion", 0),
        'SizeOfInitializedData': getattr(pe.OPTIONAL_HEADER, "SizeOfInitializedData", 0),
        'DllCharacteristics': getattr(pe.OPTIONAL_HEADER, "DllCharacteristics", 0),
        'DirectoryEntryExport': 1 if hasattr(pe, 'DIRECTORY_ENTRY_EXPORT') else 0,
        'ImageDirectoryEntryExport': pe.OPTIONAL_HEADER.DATA_DIRECTORY[0].Size if hasattr(pe, 'DIRECTORY_ENTRY_EXPORT') else 0,
        'CheckSum': getattr(pe.OPTIONAL_HEADER, "CheckSum", 0),
        'DirectoryEntryImportSize': pe.OPTIONAL_HEADER.DATA_DIRECTORY[1].Size if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT') else 0,
        'NumberOfSections': len(pe.sections),
        'MajorImageVersion': getattr(pe.OPTIONAL_HEADER, "MajorImageVersion", 0),
        'AddressOfEntryPoint': getattr(pe.OPTIONAL_HEADER, "AddressOfEntryPoint", 0),
        'SizeOfHeaders': getattr(pe.OPTIONAL_HEADER, "SizeOfHeaders", 0),
    }

    # section entropy + min virtual size
    entropies = []
    virtual_sizes = []
    for section in pe.sections:
        try:
            entropies.append(calculate_entropy(section.get_data()))
            virtual_sizes.append(section.Misc_VirtualSize)
        except Exception:
            continue

    features['SectionMinEntropy'] = min(entropies) if entropies else 0
    features['SectionMinVirtualsize'] = min(virtual_sizes) if virtual_sizes else 0

    return pd.DataFrame([features])
