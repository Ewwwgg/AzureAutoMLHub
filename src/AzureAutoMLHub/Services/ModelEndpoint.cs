using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;
using AzureAutoMLHub.Models;

namespace AzureAutoMLHub.Services;

public sealed class ModelEndpoint(HttpClient client, IConfiguration config)
{
    public string Mode(string name) =>
        Uri.TryCreate(config[$"Inference:{name}:Url"], UriKind.Absolute, out var uri)
        && !uri.IsLoopback ? "Azure / віддалений endpoint" : "Локальний API";

    public async Task<ModelPrediction> Predict(string name, object input, CancellationToken cancellationToken)
    {
        var settings = config.GetSection($"Inference:{name}");
        var token = settings["BearerToken"];
        if (!Uri.TryCreate(settings["Url"], UriKind.Absolute, out var uri) ||
            (uri.Scheme != "https" && !(uri.Scheme == "http" && uri.IsLoopback)) ||
            uri.UserInfo.Length != 0 || uri.Fragment.Length != 0 ||
            (!uri.IsLoopback && string.IsNullOrWhiteSpace(token)))
            throw new InvalidOperationException("Налаштуйте адресу endpoint та ключ доступу. Віддалена адреса має використовувати HTTPS.");

        using var request = new HttpRequestMessage(HttpMethod.Post, uri);
        request.Content = new StringContent(JsonSerializer.Serialize(input), System.Text.Encoding.UTF8, "application/json");
        if (!string.IsNullOrWhiteSpace(token))
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        using var response = await client.SendAsync(request, cancellationToken);
        if (response.StatusCode == HttpStatusCode.BadRequest)
            throw new InvalidOperationException(name == "Digits"
                ? "Не вдалося прочитати зображення цифри. Перевірте формат, розмір і контраст."
                : "Модель не прийняла ці параметри.");
        if (!response.IsSuccessStatusCode)
            throw new InvalidOperationException("Endpoint недоступний. Перевірте запуск API, адресу та ключ.");
        var prediction = await response.Content.ReadFromJsonAsync<ModelPrediction>(cancellationToken);
        if (prediction is null || !ValidLabel(name, prediction.Label)
            || (prediction.Confidence is double c && (!double.IsFinite(c) || c < 0 || c > 1)))
            throw new InvalidOperationException("Endpoint повернув неочікувану відповідь.");
        return prediction;
    }

    private static bool ValidLabel(string name, JsonElement label) => name == "Digits"
        ? label.ValueKind == JsonValueKind.Number && label.TryGetInt32(out var digit) && digit is >= 0 and <= 9
        : label.ValueKind == JsonValueKind.String && label.GetString() is "setosa" or "versicolor" or "virginica";
}
