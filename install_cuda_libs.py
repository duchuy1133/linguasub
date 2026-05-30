import os
import sys
import zipfile
import tempfile
import shutil
import urllib.request
import subprocess

# Thiet lap stdout ho tro UTF-8
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

URL = "https://github.com/Purfview/whisper-standalone-win/releases/download/libs/cuBLAS.and.cuDNN_win_v3.zip"
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu124"
TORCH_CUDA_PACKAGES = [
    "torch==2.6.0+cu124",
    "torchvision==0.21.0+cu124",
    "torchaudio==2.6.0+cu124",
]

def download_progress(block_num, block_size, total_size):
    if total_size > 0:
        percent = int(block_num * block_size * 100 / total_size)
        percent = min(100, percent)
        sys.stdout.write(f"\r[HE THONG] Dang tai thu vien CUDA: {percent}% ...")
        sys.stdout.flush()

def install_torch_cuda_runtime():
    print("\n[HE THONG] Dang cai dat bo PyTorch CUDA cho pipeline OCR GPU...")
    pip_command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--force-reinstall",
        *TORCH_CUDA_PACKAGES,
        "--index-url",
        TORCH_CUDA_INDEX,
    ]

    subprocess.run(pip_command, check=True)
    print("[THANH CONG] Da cai dat PyTorch CUDA runtime.")

def main():
    print("==================================================")
    print("LINGUASUB - CUDA & cuDNN AUTO INSTALLER FOR WINDOWS")
    print("==================================================")
    print(f"Dang tai thu vien cuDNN va Zlib tu:\n{URL}\n")
    
    temp_dir = tempfile.gettempdir()
    zip_path = os.path.join(temp_dir, "cuda_libs_temp.zip")
    extract_dir = os.path.join(temp_dir, "cuda_libs_extracted")
    
    # Xoa thu muc giai nen cu neu co
    if os.path.exists(extract_dir):
        try:
            shutil.rmtree(extract_dir)
        except Exception:
            pass
        
    try:
        # Tai file
        urllib.request.urlretrieve(URL, zip_path, download_progress)
        print("\n[HE THONG] Tai tep zip thanh cong. Dang tien hanh giai nen...")
        
        # Tao thư muc giai nen
        os.makedirs(extract_dir, exist_ok=True)
        
        # Giai nen
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
            
        print("[HE THONG] Giai nen thanh cong. Dang chuyen cac tep DLL vao thu muc du an...")
        
        # Tim tat ca file .dll
        dest_dir = os.path.abspath(os.path.dirname(__file__))
        dll_count = 0
        
        for root, dirs, files in os.walk(extract_dir):
            for file in files:
                if file.lower().endswith('.dll'):
                    src_file = os.path.join(root, file)
                    dest_file = os.path.join(dest_dir, file)
                    print(f" -> Dang sao chep: {file} vao {dest_dir}")
                    shutil.copy2(src_file, dest_file)
                    dll_count += 1

        install_torch_cuda_runtime()
                    
        print(f"\n[THANH CONG] Da tu dong cai dat va cau hinh {dll_count} thu vien CUDA GPU thanh cong!")
        print("Da hoan thanh bo Whisper GPU + OCR GPU. Hay khoi dong lai LinguaSub.")
        
    except Exception as e:
        print(f"\n[LOI CRITICAL] Co loi xay ra trong qua trinh cai dat: {str(e)}")
        print("Vui long kiem tra lai ket noi mang va thu chay lai script nay.")
        # Don dep file do dang
        if os.path.exists(zip_path):
            try:
                os.remove(zip_path)
            except Exception:
                pass
    finally:
        # Don dep tai nguyen tam
        if os.path.exists(zip_path):
            try:
                os.remove(zip_path)
            except Exception:
                pass
        if os.path.exists(extract_dir):
            try:
                shutil.rmtree(extract_dir)
            except Exception:
                pass
        print("==================================================")

if __name__ == "__main__":
    main()
