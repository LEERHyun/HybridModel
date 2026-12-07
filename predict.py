import torch
import torchvision.transforms as transforms
from PIL import Image
from arch.model import HybridSplitNet
import numpy as np
import torch.nn.functional as F
import cv2
import argparse
from skimage.metrics import structural_similarity as ssim



def preprocess_image(image_cv):

    # BGR to RGB
    image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)    
    transform = transforms.ToTensor()
    image_tensor = transform(image_rgb).unsqueeze(0)
    
    return image_tensor


def postprocess_image(tensor):
    """
    Convert PyTorch tensor (RGB, CHW) to OpenCV image (BGR, HWC)
    """
    # Remove batch dimension and move to CPU
    tensor = tensor.squeeze(0).cpu()
    
    # Clamp to [0, 1] and convert to numpy
    tensor = torch.clamp(tensor, 0, 1)
    image_np = tensor.permute(1, 2, 0).numpy()  # (C, H, W) -> (H, W, C)
    
    # Scale to [0, 255] and convert to uint8
    image_np = (image_np * 255).astype(np.uint8)
    
    # RGB to BGR for OpenCV
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    return image_bgr

def calculate_ssim(img1, img2):
    """
    Calculate SSIM between two RGB images (uint8, HWC).
    Returns mean SSIM across channels.
    """
    score = ssim(img1, img2, channel_axis=2, data_range=255)
    return score

def main():
    parser = argparse.ArgumentParser(description='Image Denoising with HybridSplitNet')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the model checkpoint')
    parser.add_argument('--noisy_image', type=str, required=True,
                        help='Path to the noisy input image')
    parser.add_argument('--gt_image', type=str, default=None,
                        help='Path to the ground truth image')
    parser.add_argument('--output_path', type=str, default='output.png',
                        help='Path to save the denoised output image')
    parser.add_argument('--ffn_expansion_factor', type=int, default=2,
                        help='FFN expansion factor for the model')
    parser.add_argument('--precision', type=str, default='fp16', choices=['fp16', 'fp32'],
                        help='Inference precision')

    args = parser.parse_args()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    dtype = torch.float16 if args.precision == 'fp16' else torch.float32

    model = HybridSplitNet(base_channels=32)
    model.to(dtype)
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:          
        checkpoint = checkpoint['model_state_dict']
    ckpt_dtypes = {v.dtype for v in checkpoint.values() if torch.is_tensor(v)}
    model.load_state_dict(checkpoint)             
    model.to(device)
    model.eval()

    model_dtypes = {p.dtype for p in model.parameters()}
    print(f"Checkpoint dtype: {ckpt_dtypes} → Model dtype: {model_dtypes}")
    print("Model loaded successfully!")


    # Load images
    noisy_image = cv2.imread(args.noisy_image)
    input_tensor = preprocess_image(noisy_image).to(device, dtype)   

    #Run Model
    print("Running denoising...")
    with torch.no_grad():
        output_tensor = model(input_tensor)
    print(f"Output dtype: {output_tensor.dtype}")

    if not torch.isfinite(output_tensor).all():
        n_bad = (~torch.isfinite(output_tensor)).sum().item()
        print(f"⚠ 출력에 NaN/Inf {n_bad}개 발생 (fp16 overflow 가능성)")
        output_tensor = torch.nan_to_num(output_tensor)

    output_image = postprocess_image(output_tensor.float())   
    
    # Calculate PSNR

    output_image_rgb = cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB)
    
    if args.gt_image is not None:
        gt_image = cv2.imread(args.gt_image)
        gt_image_rgb = cv2.cvtColor(gt_image, cv2.COLOR_BGR2RGB)

        psnr = cv2.PSNR(gt_image_rgb, output_image_rgb)
        ssim_score = calculate_ssim(gt_image_rgb, output_image_rgb)

        print(f"PSNR: {psnr:.2f} dB")
        print(f"SSIM: {ssim_score:.4f}")
    
    # Save output image
    cv2.imwrite(args.output_path, output_image)
    print(f"Output image saved to {args.output_path}")
    
    # Display output image
    cv2.imshow("Denoised Output", output_image)
    print("Press any key to close the window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()   
    
    
if __name__ == "__main__":
    main()
