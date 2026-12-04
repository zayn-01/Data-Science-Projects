# Dataset setup

The Hillstrom email experiment dataset is not included in this repository.
Do not upload `hillstrom.csv` or derived artifacts to GitHub. The repository
`.gitignore` excludes `data/*` except this README and excludes `artifacts/`.

Obtain `hillstrom.csv` from the original source and review its terms before
redistributing it:

- [MineThatData: E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
- [CSV download](http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv)

From the project root on Windows PowerShell, download and save the file as
`data/hillstrom.csv`:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
curl.exe --fail --location --silent --show-error `
  "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv" `
  --output "data/hillstrom.csv"
```

The source page describes the experiment and dataset but does not state a data
license. The MIT license in this repository applies only to this project's code;
it does not grant rights to the dataset.

The source file used for this project has SHA-256
`0E5893329D8B93CEFECC571777672028290AB69865718020C78C7284F291AECE`.
After downloading, verify it with:

```powershell
Get-FileHash data\hillstrom.csv -Algorithm SHA256
```
