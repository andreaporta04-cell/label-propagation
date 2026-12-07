"""Copy the saved result figures used on the slides into slides/img (and crop the alpha-control panel)."""
import os
from PIL import Image
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"..",".."))
IMG=os.path.join(os.path.dirname(__file__),"..","deck","img")
src=lambda *p: os.path.join(ROOT,*p)
alpha=src("results","local","scratch","figures","08_nw_harmonic_repeated.png")
Image.open(alpha).crop((0,120,720,775)).save(os.path.join(IMG,"alpha_raw_crop.png"))  # left panel: raw paired draws
Image.open(alpha).save(os.path.join(IMG,"fig_08_nw_harmonic_repeated.png"))
for f in ["07_accuracy_vs_sigma_harmonic","13_representation_differences","14_svm_sigma_loo_surface"]:
    Image.open(src("results","figures",f+".png")).save(os.path.join(IMG,"fig_"+f+".png"))
print("figures copied")
