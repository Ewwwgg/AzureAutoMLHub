using System.Globalization;
using Microsoft.AspNetCore.Mvc;
using AzureAutoMLHub.Models;
using AzureAutoMLHub.Services;

namespace AzureAutoMLHub.Controllers;

[AutoValidateAntiforgeryToken]
public sealed class LabController(ModelEndpoint endpoint) : Controller
{
    [HttpGet("/")]
    public IActionResult Index() => View();

    [HttpGet("/iris")]
    public IActionResult Iris()
    {
        ViewData["Mode"] = endpoint.Mode("Iris");
        return View(new IrisInput());
    }

    [HttpPost("/iris")]
    public async Task<IActionResult> Iris([Bind("SepalLength,SepalWidth,PetalLength,PetalWidth")] IrisInput input, CancellationToken ct)
    {
        ViewData["Mode"] = endpoint.Mode("Iris");
        if (ModelState.IsValid)
        {
            var inputs = new[] { input.SepalLength, input.SepalWidth, input.PetalLength, input.PetalWidth };
            var values = new double[4];
            var valid = true;
            for (var i = 0; i < inputs.Length; i++)
            {
                valid &= double.TryParse(inputs[i]?.Trim().Replace(',', '.'),
                    NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out values[i])
                    && double.IsFinite(values[i]) && values[i] is >= 0.1 and <= 20;
            }
            if (!valid) ModelState.AddModelError("", "Заповніть усі чотири поля (0,1–20 см).");
            else input.Prediction = await Score("Iris", new { values }, ct);
        }
        return View(input);
    }

    [HttpGet("/digits")]
    public IActionResult Digits()
    {
        ViewData["Mode"] = endpoint.Mode("Digits");
        return View();
    }

    [HttpPost("/digits"), RequestSizeLimit(1_100_000), RequestFormLimits(MultipartBodyLengthLimit = 1_048_576)]
    public async Task<IActionResult> Digits(IFormFile? image, CancellationToken ct)
    {
        ViewData["Mode"] = endpoint.Mode("Digits");
        if (image is null || image.Length is < 8 or > 1_048_576 ||
            image.ContentType is not ("image/png" or "image/jpeg"))
        {
            ModelState.AddModelError("", "Оберіть PNG або JPEG розміром до 1 МіБ.");
            return View();
        }

        using var memory = new MemoryStream((int)image.Length);
        await image.CopyToAsync(memory, ct);
        var bytes = memory.ToArray();
        bool valid = image.ContentType == "image/png"
            ? bytes.AsSpan().StartsWith(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 })
            : bytes.AsSpan().StartsWith(new byte[] { 255, 216, 255 });
        if (!valid)
        {
            ModelState.AddModelError("", "Вміст файлу не відповідає формату PNG або JPEG.");
            return View();
        }
        var base64 = Convert.ToBase64String(bytes);
        var prediction = await Score("Digits", new { imageBase64 = base64 }, ct);
        if (prediction is not null) ViewData["Preview"] = $"data:{image.ContentType};base64,{base64}";
        return View(prediction);
    }

    [HttpGet("/error")]
    public IActionResult Error() => Problem("Спробуйте ще раз.");

    private async Task<ModelPrediction?> Score(string name, object input, CancellationToken ct)
    {
        try { return await endpoint.Predict(name, input, ct); }
        catch (InvalidOperationException ex) { ModelState.AddModelError("", ex.Message); }
        catch (Exception ex) when (!ct.IsCancellationRequested
            && ex is HttpRequestException or OperationCanceledException or System.Text.Json.JsonException)
        { ModelState.AddModelError("", "Не вдалося отримати прогноз. Перевірте endpoint і повторіть спробу."); }
        return null;
    }
}
