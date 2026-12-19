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
