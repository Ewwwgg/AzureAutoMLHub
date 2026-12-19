using System.ComponentModel.DataAnnotations;
using System.Text.Json;

namespace AzureAutoMLHub.Models;

public sealed class IrisInput
{
    private const string RangeMessage = "Введіть число від 0,1 до 20 см.";
    [Display(Name = "Довжина чашолистка"), Required(ErrorMessage = RangeMessage)]
    public string? SepalLength { get; set; } = "5,1";
    [Display(Name = "Ширина чашолистка"), Required(ErrorMessage = RangeMessage)]
    public string? SepalWidth { get; set; } = "3,5";
    [Display(Name = "Довжина пелюстки"), Required(ErrorMessage = RangeMessage)]
    public string? PetalLength { get; set; } = "1,4";
    [Display(Name = "Ширина пелюстки"), Required(ErrorMessage = RangeMessage)]
    public string? PetalWidth { get; set; } = "0,2";
    public ModelPrediction? Prediction { get; set; }
}

public sealed record ModelPrediction(JsonElement Label, double? Confidence)
{
    public string DisplayLabel => Label.ToString();
}
