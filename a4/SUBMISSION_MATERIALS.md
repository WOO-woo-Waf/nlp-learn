# A4 Submission Materials Checklist

## Submit

Submit these files unless the instructor explicitly asks for extra artifacts:

- `run_sft.py`
- `responses.json`
- final report PDF converted from `A4_SFT_Report.md`

## Usually Do Not Submit

The model checkpoint is large and is not listed in the assignment's submit section. Keep it locally/remotely, but do not upload it unless the platform or TA explicitly asks for model weights.

Final checkpoint location:

```text
/home/data/nas_hdd/jinglong/waf/A4/sft_355M_mask_from_nonmask_lr1e5_epoch2.pth
```

## Report Figure

Use this loss curve in the report:

```text
loss_355M_mask_from_nonmask_lr1e5_epoch2.pdf
```

Export this PDF to PNG with this exact filename, because `A4_SFT_Report.md` already references it:

```text
loss_355M_mask_from_nonmask_lr1e5_epoch2.png
```

## Screenshots to Take

Take two terminal screenshots. Open a terminal in:

```text
D:\buff\nlp\a4
```

### Screenshot 1: Non-masking LLM-as-a-judge

Run:

```powershell
Get-Content .\eval_355M_mask0_https.log | Select-Object -Last 8
```

The screenshot should show:

```text
Ollama server reachable at: https://10.16.76.75:8443
Number of scores: 110 of 110
Average score: 2.37
```

Save it with this exact filename:

```text
screenshot_eval_nonmask.png
```

### Screenshot 2: Masking LLM-as-a-judge

Run:

```powershell
Get-Content .\eval_355M_mask_from_nonmask_lr1e5_epoch2_https.log | Select-Object -Last 8
```

The screenshot should show:

```text
Ollama server reachable at: https://10.16.76.75:8443
Number of scores: 110 of 110
Average score: 2.50
```

Save it with this exact filename:

```text
screenshot_eval_mask.png
```

## Notes for the Report

- Non-masking condition: `responses_355M_mask0.json`, score `2.37`.
- Masking condition: `responses.json`, score `2.50`.
- The final mask model used two-stage training: non-mask SFT first, then mask SFT from the non-mask checkpoint.
